"""Paired 3D hand reconstruction metrics."""

from collections.abc import Mapping

import numpy as np


Archive = Mapping[str, np.ndarray]


def _ids(archive: Archive) -> list[str]:
    ids = np.asarray(archive["ids"])
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iUSu":
        raise ValueError("ids must be a non-empty 1-D array of strings or integers")
    ids = ids.astype(str).tolist()
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("ids must be unique and non-empty")
    return ids


def _points(archive: Archive, name: str, count: int, dimensions: int = 3) -> np.ndarray:
    value = np.asarray(archive[name], dtype=np.float64)
    if value.ndim != 3 or value.shape[0] != count or value.shape[1] < 1 or value.shape[2] != dimensions:
        raise ValueError(f"{name} must have shape [N, P, {dimensions}] with one row per id")
    return value


def _mask(archive: Archive, name: str, reference: np.ndarray) -> np.ndarray:
    if name not in archive:
        return np.isfinite(reference).all(axis=-1)
    mask = np.asarray(archive[name])
    if mask.shape != reference.shape[:2] or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{name} must have shape [N, P] and contain only 0 or 1")
    mask = mask.astype(bool)
    if not np.isfinite(reference[mask]).all():
        raise ValueError(f"{name} marks a non-finite reference point as valid")
    return mask


def _order(predictions: Archive, target: list[str]) -> list[int]:
    by_id = {item: index for index, item in enumerate(_ids(predictions))}
    if by_id.keys() != set(target):
        raise ValueError("Baseline, adapted, and ground truth must contain the same sample IDs")
    return [by_id[item] for item in target]


def _pa(prediction: np.ndarray, reference: np.ndarray) -> float | None:
    """Fit one proper rotation, translation and uniform scale to a hand."""
    centred_prediction = prediction - prediction.mean(axis=0)
    centred_reference = reference - reference.mean(axis=0)
    if len(prediction) < 3 or any(
        np.linalg.matrix_rank(points) < 2 for points in (centred_prediction, centred_reference)
    ):
        return None
    left, singular, right_t = np.linalg.svd(centred_prediction.T @ centred_reference)
    signs = np.ones(3)
    if np.linalg.det(left @ right_t) < 0:
        signs[-1] = -1
    rotation = (left * signs) @ right_t
    scale = (singular @ signs) / np.square(centred_prediction).sum()
    aligned = scale * centred_prediction @ rotation + reference.mean(axis=0)
    return float(np.linalg.norm(aligned - reference, axis=1).mean())


def _summarise(pairs: list[tuple[float, float]], factor: float) -> dict:
    if not pairs:
        return {"n": 0, "baseline": None, "adapted": None, "reduction": None}
    baseline, adapted = np.asarray(pairs).mean(axis=0) * factor
    return {
        "n": len(pairs),
        "baseline": float(baseline),
        "adapted": float(adapted),
        "reduction": float(baseline - adapted),
    }


def _distances(
    baseline: np.ndarray,
    adapted: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    origins: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    origin_valid: np.ndarray,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    unaligned, aligned = [], []
    for index, valid in enumerate(mask):
        if not valid.any():
            continue
        before, after, target = (arr[index, valid] for arr in (baseline, adapted, reference))
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError(f"Non-finite prediction at a valid reference point in row {index}")
        if origin_valid[index]:
            if origins is None:
                before_raw, after_raw, target_raw = before, after, target
            else:
                before_raw, after_raw, target_raw = (
                    points - origin[index] for points, origin in zip((before, after, target), origins)
                )
            unaligned.append(tuple(float(np.linalg.norm(x - target_raw, axis=1).mean()) for x in (before_raw, after_raw)))
        paired_pa = (_pa(before, target), _pa(after, target))
        if paired_pa[0] is not None and paired_pa[1] is not None:
            aligned.append(paired_pa)
    return unaligned, aligned


def evaluate_pair(
    baseline: Archive,
    adapted: Archive,
    ground_truth: Archive,
    *,
    input_units: str = "m",
    coordinate_mode: str = "wrist-relative",
    wrist_index: int = 0,
) -> dict:
    """Report paired per-hand averages in millimetres, matched by sample ID."""
    units_to_mm = {"m": 1000.0, "mm": 1.0}
    if input_units not in units_to_mm or coordinate_mode not in {"wrist-relative", "camera"}:
        raise ValueError("Use metres or millimetres and wrist-relative or camera coordinates")
    ids = _ids(ground_truth)
    n = len(ids)
    before_order, after_order = _order(baseline, ids), _order(adapted, ids)

    def get_triplet(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        before = _points(baseline, name, n)[before_order]
        after = _points(adapted, name, n)[after_order]
        truth = _points(ground_truth, name, n)
        if before.shape != truth.shape or after.shape != truth.shape:
            raise ValueError(f"Point correspondence differs between inputs for {name}")
        return before, after, truth

    joints = get_triplet("joints")
    joint_mask = _mask(ground_truth, "joint_mask", joints[2])
    origins, origin_valid = None, np.ones(n, dtype=bool)
    if coordinate_mode == "wrist-relative":
        if not 0 <= wrist_index < joints[2].shape[1]:
            raise ValueError("wrist_index is outside the joint array")
        origins = tuple(value[:, wrist_index] for value in joints)
        origin_valid = joint_mask[:, wrist_index]
        if any(not np.isfinite(origin[origin_valid]).all() for origin in origins[:2]):
            raise ValueError("Non-finite predicted wrist at a valid reference wrist")

    factor = units_to_mm[input_units]
    raw, pa = _distances(*joints, joint_mask, origins, origin_valid)
    report = {
        "units": "mm",
        "n_samples": n,
        "coordinate_mode": coordinate_mode,
        "mpjpe": _summarise(raw, factor),
        "pa_mpjpe": _summarise(pa, factor),
    }
    if "vertices" in ground_truth:
        missing = [name for name, archive in (("baseline", baseline), ("adapted", adapted)) if "vertices" not in archive]
        if missing:
            raise ValueError(f"Ground truth contains vertices but {' and '.join(missing)} does not")
        vertices = get_triplet("vertices")
        vertex_mask = _mask(ground_truth, "vertex_mask", vertices[2])
        raw, pa = _distances(*vertices, vertex_mask, origins, origin_valid)
        report.update(mpvpe=_summarise(raw, factor), pa_mpvpe=_summarise(pa, factor))
    return report
