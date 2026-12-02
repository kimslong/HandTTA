"""Extract source features or run baseline and adapted predictions on hand crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .adaptation import OnlineAdapter, feature_vectors
from .backbones import load_backbone
from .manifest import read_manifest, batches, read_rgb
from .source_stats import fit_statistics


PATH_FIELDS = {
    "checkpoint", "model_config", "mano_dir", "mano_mean_params", "source_dir", "kernel_dir",
    "joint_regressor", "assets_dir", "parameters", "statistics", "hnet", "depth_checkpoint",
}


def load_config(path):
    def resolve(entries):
        return {key: (path.resolve().parent / Path(value).expanduser()).resolve()
                if key in PATH_FIELDS else resolve(value) if isinstance(value, dict) else value
                for key, value in entries.items()}

    return resolve(json.loads(path.read_text(encoding="utf-8")))


def save_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def module_features(model, rgb, readout):
    with torch.no_grad():
        return feature_vectors(model(rgb, readout=readout).features).cpu().numpy()


def store_prediction(destination, prediction, group):
    # Manifests contain canonical crops. Reflect 3D coordinates for original left hands.
    joints = prediction.joints_3d.detach().float().cpu().numpy().copy()
    vertices = prediction.vertices.detach().float().cpu().numpy().copy()
    for i, row in enumerate(group):
        if not row.right:
            joints[i, :, 0] *= -1
            vertices[i, :, 0] *= -1
    for key, value in (("joints", joints), ("vertices", vertices),
                       ("crop_uv", prediction.joints_2d.detach().float().cpu().numpy())):
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Non-finite {key} predictions")
        destination[key].append(value)


def make_descriptor(model):
    from .geometry import StructuralDescriptor

    mano = getattr(model, "mano", None)
    if mano is None:
        mano = getattr(model.model, "mano", None)
    if mano is None:
        raise ValueError("This model did not expose a MANO topology")
    return StructuralDescriptor(mano.faces, mano.lbs_weights, model.mean.device)


def run(args):
    config = load_config(args.config)
    model = load_backbone(config["model"], args.device)
    if args.action == "parameters":
        modules = dict(model.named_modules())
        norm_types = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.modules.batchnorm._BatchNorm)
        for name, parameter in model.named_parameters():
            parent, _, _ = name.rpartition(".")
            if parameter.is_floating_point() and (args.all or isinstance(modules[parent], norm_types)):
                print(name)
        return
    readout = config["model"].get("readout", model.default_readout)
    metadata = dict(model_name=model.name, readout=readout)
    rows = read_manifest(args.manifest)
    if args.action == "source":
        feature_batches = []
        for group in batches(rows, args.batch_size):
            rgb = model.prepare_images([read_rgb(row.image) for row in group])
            feature_batches.append(module_features(model, rgb, readout))
        features = np.concatenate(feature_batches)
        if args.labels is not None:
            with np.load(args.labels, allow_pickle=False) as source:
                ids = source['ids'].astype(str).tolist()
                lookup = {value: idx for idx, value in enumerate(ids)}
                if len(lookup) != len(ids) or any(row.id not in lookup for row in rows):
                    raise ValueError("The source labels must uniquely cover the manifest IDs")
                index = [lookup[row.id] for row in rows]
                joints = torch.as_tensor(source['joints'][index], device=model.mean.device).clone()
                vertices = torch.as_tensor(source['vertices'][index], device=model.mean.device).clone()
            for i, row in enumerate(rows):
                if not row.right:
                    joints[i, :, 0] *= -1
                    vertices[i, :, 0] *= -1
            descriptor = make_descriptor(model)
            with torch.no_grad():
                targets = torch.cat([descriptor.encode(joints[start:start + args.batch_size],
                                                       vertices[start:start + args.batch_size]).cpu()
                                     for start in range(0, len(rows), args.batch_size)]).numpy()
        else:
            targets = None
        if args.rank is not None:
            save_npz(args.statistics, **fit_statistics(features, args.rank), **metadata)
        if args.features is not None:
            paired = {} if targets is None else {"descriptors": targets}
            save_npz(args.features, ids=np.asarray([row.id for row in rows]), features=features, **metadata, **paired)
        return
    if args.action == "predict":
        prediction = {key: [] for key in ("joints", "vertices", "crop_uv")}
        for group in batches(rows, args.batch_size):
            rgb = model.prepare_images([read_rgb(row.image) for row in group])
            with torch.no_grad():
                store_prediction(prediction, model(rgb), group)
        save_npz(args.output, ids=np.asarray([row.id for row in rows]),
                 **{key: np.concatenate(values) for key, values in prediction.items()})
        return
    options = config["adaptation"]
    descriptor = make_descriptor(model) if "hnet" in options else None
    adapter = OnlineAdapter(model, options, metadata, descriptor)
    depth = None
    if "depth_checkpoint" in options:
        if any(row.teacher_image is not None for row in rows):
            raise ValueError("Use either on-the-fly depth or manifest teacher images")
        if not adapter.geometry_weight:
            raise ValueError("Depth teachers require the geometry objective")
        from .depth_view import DepthEnhancer

        depth = DepthEnhancer(options["depth_checkpoint"], args.device, float(options["depth_strength"]))
    if adapter.feature_weight and (args.batch_size < 2 or len(rows) < 2):
        raise ValueError("Feature alignment needs at least two hands in a batch")
    prediction = {key: [] for key in ("joints", "vertices", "crop_uv")}
    for group in batches(rows, args.batch_size):
        images = [read_rgb(row.image) for row in group]
        rgb = model.prepare_images(images)
        teacher = None
        if adapter.geometry_weight and depth is not None:
            teacher = model.prepare_images([depth(image) for image in images])
        elif adapter.geometry_weight and any(row.teacher_image is not None for row in group):
            teacher = model.prepare_images([image if row.teacher_image is None else read_rgb(row.teacher_image)
                                            for row, image in zip(group, images)])
        # A final singleton has no target variance estimate. Use the current EMA weights.
        output = adapter.predict(rgb) if adapter.feature_weight and len(group) == 1 else adapter.step(rgb, teacher)
        store_prediction(prediction, output, group)
    save_npz(args.output, ids=np.asarray([row.id for row in rows]),
             **{key: np.concatenate(values) for key, values in prediction.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("parameters", "source", "predict", "adapt"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--device", required=True)
        if name == "parameters":
            sub.add_argument("--all", action="store_true", help="Include parameters outside normalisation layers")
            continue
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--batch-size", type=int, required=True)
        if name == "source":
            sub.add_argument("--features", type=Path)
            sub.add_argument("--statistics", type=Path)
            sub.add_argument("--rank", type=int)
            sub.add_argument("--labels", type=Path, help="Optional source joints and mesh annotations for H-Net training")
        else:
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(args, "batch_size") and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.action == "source" and ((args.rank is None) != (args.statistics is None)
                                    or (args.features is None and args.statistics is None)):
        parser.error("Provide --features, or --statistics and --rank together, or both")
    if args.action == "source" and args.labels is not None and args.features is None:
        parser.error("--labels requires --features")
    run(args)


if __name__ == "__main__":
    main()
