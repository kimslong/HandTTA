"""Score paired 2D predictions by percentage of correct keypoints (PCK)."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .metrics import Archive, _ids, _order, _points


def evaluate_pck(
    baseline: Archive,
    adapted: Archive,
    ground_truth: Archive,
    thresholds: list[float],
) -> dict:
    """Evaluate original-pixel keypoints using the original hand-box side."""
    ids = _ids(ground_truth)
    count = len(ids)
    target = _points(ground_truth, "joints_2d", count, dimensions=2)
    side = np.asarray(ground_truth["box_side"], dtype=np.float64)
    if side.shape != (count,) or not np.isfinite(side).all() or np.any(side <= 0):
        raise ValueError("box_side must contain one finite positive pixel length per id")

    confidence = np.asarray(ground_truth["confidence"], dtype=np.float64)
    if confidence.shape != target.shape[:2] or not np.isfinite(confidence).all():
        raise ValueError("confidence must have shape [N, J] with one value per keypoint")
    valid = confidence > 0.5
    if not np.isfinite(target[valid]).all():
        raise ValueError("A valid keypoint has non-finite coordinates")
    joint_counts = valid.sum(axis=0)
    if not (joint_counts > 0).any():
        raise ValueError("No reference joints have confidence above 0.5")

    transform = None
    field = "joints_2d"
    if "crop_to_image" in ground_truth:
        transform = np.asarray(ground_truth["crop_to_image"], dtype=np.float64)
        if transform.shape != (count, 2, 3) or not np.isfinite(transform).all():
            raise ValueError("crop_to_image must contain a finite [2, 3] affine transform per id")
        field = "crop_uv"

    def distances(predictions: Archive) -> np.ndarray:
        points = _points(predictions, field, count, dimensions=2)[_order(predictions, ids)]
        if points.shape != target.shape:
            raise ValueError("The predicted and reference keypoint arrays have different shapes")
        if transform is not None:
            points = points @ transform[:, :, :2].transpose(0, 2, 1) + transform[:, None, :, 2]
        if not np.isfinite(points[valid]).all():
            raise ValueError("A prediction is non-finite at a valid reference joint")
        return np.linalg.norm(points - target, axis=2)

    ts = np.asarray(thresholds, dtype=np.float64)
    if ts.ndim != 1 or len(ts) == 0 or not np.isfinite(ts).all() or np.any(ts <= 0):
        raise ValueError("Supply at least one finite positive PCK threshold")
    if len(np.unique(ts)) != len(ts):
        raise ValueError("PCK thresholds must be unique")
    before = distances(baseline)
    after = distances(adapted)
    available = joint_counts > 0
    result = []
    for threshold in ts:
        cutoff = side[:, None] * threshold

        def percentage(error: np.ndarray) -> float:
            hits = ((error <= cutoff) & valid).sum(axis=0)
            return float(100 * (hits[available] / joint_counts[available]).mean())

        initial, updated = percentage(before), percentage(after)
        result.append({"threshold": float(threshold), "baseline": initial,
                       "adapted": updated, "improvement_pp": updated - initial})

    return {"units": "%", "n_samples": count, "n_joint_types": int(available.sum()), "pck": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, required=True)
    parser.add_argument("--output", type=Path, help="Write the report to a new JSON file")
    args = parser.parse_args()
    try:
        with ExitStack() as opened:
            baseline, adapted, ground_truth = (
                opened.enter_context(np.load(path, allow_pickle=False))
                for path in (args.baseline, args.adapted, args.ground_truth)
            )
            report = evaluate_pck(baseline, adapted, ground_truth, args.thresholds)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
