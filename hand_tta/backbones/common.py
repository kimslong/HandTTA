"""Input preprocessing, checkpoint loading and differentiable model readouts."""

from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module, util
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn


VENDOR_ROOT = Path(__file__).resolve().parents[2] / "third_party"
CHAIN_ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


@dataclass
class HandPrediction:
    joints_3d: Tensor
    joints_2d: Tensor
    vertices: Tensor
    features: Tensor | None
    raw: dict

    def geometry(self):
        terms = {"joints": self.joints_3d, "crop_uv": self.joints_2d, "vertices": self.vertices}
        if "pred_mano_params" in self.raw:
            mano = self.raw["pred_mano_params"]
            terms["pose"] = torch.cat([mano[k].flatten(1) for k in ("global_orient", "hand_pose")], dim=1)
            terms["shape"] = mano["betas"]
        return terms


def asset(config, key, *, directory=False):
    if not config.get(key):
        raise ValueError(f"Set {key} in the model configuration")
    path = Path(config[key]).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"Invalid {key}: {path}")
    return path


def import_source(package, directory):
    directory = Path(directory).resolve()
    if not (directory / package).is_dir():
        raise FileNotFoundError(f"Expected {package} Python source in {directory}")
    # Use the requested checkout even when another version is installed.
    if str(directory) in sys.path:
        sys.path.remove(str(directory))
    sys.path.insert(0, str(directory))
    spec = util.find_spec(package)
    expected = directory / package
    if spec is None or not any(Path(p).resolve() == expected for p in spec.submodule_search_locations or []):
        raise RuntimeError(f"Another {package} version is already loaded. Start a new process.")
    return import_module(package)


def checkpoint_state(path, *, lightning=False):
    safe_types = []
    if lightning:
        from yacs.config import CfgNode

        safe_types = [CfgNode, defaultdict, Any, dict, list, int, bool, str, float]
        if util.find_spec("omegaconf") is not None:
            from omegaconf import DictConfig, ListConfig
            from omegaconf.base import ContainerMetadata, Metadata
            from omegaconf.nodes import AnyNode

            safe_types.extend([DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode])
    with torch.serialization.safe_globals(safe_types):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        raise TypeError("Expected a PyTorch state dictionary")
    state = payload.get("state_dict", payload)
    if not state or not all(isinstance(v, Tensor) for v in state.values()):
        raise ValueError("Checkpoint does not contain model tensors")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return state


class BackboneAdapter(nn.Module):
    def __init__(self, model, name, resolution, mean, std, default_readout):
        super().__init__()
        self.model = model
        self.name = name
        self.resolution = resolution
        self.default_readout = default_readout
        self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1), persistent=False)

    def prepare_images(self, images):
        resized = []
        for image in images:
            if isinstance(image, np.ndarray):
                if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                    raise ValueError("Expected H x W x 3 uint8 crop arrays")
                image = Image.fromarray(image, "RGB")
            image = image.convert("RGB").resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
            resized.append(np.asarray(image))
        if not resized:
            raise ValueError("Provide at least one RGB crop")
        pixels = torch.from_numpy(np.stack(resized)).to(device=self.mean.device, dtype=self.mean.dtype)
        return (pixels.permute(0, 3, 1, 2) / 255 - self.mean) / self.std

    def forward(self, images, readout=None):
        if readout is None:
            return self.decode(self.forward_raw(images), None)
        path = readout.removeprefix("model.")
        module = self.model.get_submodule(path)
        features = []

        def capture(_module, inputs):
            if not inputs or not isinstance(inputs[0], Tensor):
                raise ValueError(f"Readout {path} must receive a Tensor as its first input")
            features.append(inputs[0])

        hook = module.register_forward_pre_hook(capture)
        try:
            raw = self.forward_raw(images)
        finally:
            hook.remove()
        if not features:
            raise ValueError(f"Readout did not run: {path}")
        values = features[-1]
        if values.ndim not in (2, 3) or values.shape[0] != len(images):
            raise ValueError(f"Readout must produce B x D or B x T x D features: {path}")
        if self.name == "fastmetro" and path == self.default_readout:
            values = values[:, :self.model.num_joints]
        return self.decode(raw, values)


def load_backbone(config, device):
    """Construct a model from a user-supplied checkpoint and local assets."""
    name = config.get("name")
    if name not in {"wilor", "hamer", "fastmetro", "hamba"}:
        raise ValueError("Choose wilor, hamer, fastmetro or hamba")
    config = dict(config)
    config.setdefault("source_dir", VENDOR_ROOT / name)
    if name == "fastmetro":
        from .fastmetro import load_fastmetro

        adapter = load_fastmetro(config)
    else:
        from .mano import load_mano_backbone

        adapter = load_mano_backbone(config, torch.device(device))
    return adapter.to(device).eval().requires_grad_(False)
