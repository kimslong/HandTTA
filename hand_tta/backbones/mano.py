"""Shared adapter for the WiLoR, HaMeR and Hamba MANO regressors."""

from importlib import import_module
import sys

import torch

from .common import BackboneAdapter, CHAIN_ORDER, HandPrediction, asset, checkpoint_state, import_source


MODEL_CLASS = {"wilor": "WiLoR", "hamer": "HAMER", "hamba": "HAMBA"}
READOUT = {"wilor": "backbone.decpose", "hamer": "mano_head.decpose", "hamba": "mano_head.decpose"}


class ManoAdapter(BackboneAdapter):
    def __init__(self, model, name, cfg):
        super().__init__(model, name, int(cfg.MODEL.IMAGE_SIZE), cfg.MODEL.IMAGE_MEAN,
                         cfg.MODEL.IMAGE_STD, READOUT[name])
        if model.mano.joint_map.tolist() != CHAIN_ORDER:
            raise ValueError("Unexpected MANO joint map in this backbone")

    def forward_raw(self, images):
        return self.model({"img": images})

    def decode(self, raw, features):
        joints = raw["pred_keypoints_3d"][:, :21]
        return HandPrediction(joints, (raw["pred_keypoints_2d"][:, :21] + 0.5) * self.resolution,
                              raw["pred_vertices"], features, raw)


def load_mano_backbone(config, device):
    name = config["name"]
    checkpoint = asset(config, "checkpoint")
    config_path = asset(config, "model_config")
    mano_path = asset(config, "mano_dir", directory=True) / "MANO_RIGHT.pkl"
    if not mano_path.is_file():
        raise FileNotFoundError(f"Missing right-hand MANO template: {mano_path}")
    mean_path = asset(config, "mano_mean_params")
    source_dir = asset(config, "source_dir", directory=True)
    if name == "hamba":
        if device.type != "cuda":
            raise ValueError("The supported Hamba checkpoint requires CUDA and its Oflex kernel")
        if config.get("kernel_dir"):
            sys.path.insert(0, str(asset(config, "kernel_dir", directory=True)))
        try:
            import_module("selective_scan_cuda_oflex")
        except ImportError as exc:
            raise ImportError("Build Hamba's Oflex kernel and supply kernel_dir or install it in the environment") from exc

    import_source(name, source_dir)
    get_config = import_module(f"{name}.configs").get_config
    model_class = getattr(import_module(f"{name}.models"), MODEL_CLASS[name])
    cfg = get_config(str(config_path), update_cachedir=False)
    cfg.defrost()
    if cfg.MODEL.BACKBONE.TYPE != "vit":
        raise ValueError(f"Use a ViT model configuration for {name}.")
    if "BBOX_SHAPE" not in cfg.MODEL:
        if int(cfg.MODEL.IMAGE_SIZE) != 256:
            raise ValueError("Supply MODEL.BBOX_SHAPE for this model configuration")
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    cfg.MODEL.pop("PRETRAINED_WEIGHTS_INIT_REGRESSION", None)
    cfg.MANO.MODEL_PATH = str(mano_path)
    cfg.MANO.MEAN_PARAMS = str(mean_path)
    if "DATA_DIR" in cfg.MANO:
        cfg.MANO.DATA_DIR = str(mano_path.parent)
    if config.get("joint_regressor"):
        cfg.MANO.JOINT_REGRESSOR_EXTRA = str(asset(config, "joint_regressor"))
    else:
        cfg.MANO.pop("JOINT_REGRESSOR_EXTRA", None)
    cfg.freeze()
    model = model_class(cfg, init_renderer=False)
    model.load_state_dict(checkpoint_state(checkpoint, lightning=True), strict=True)
    return ManoAdapter(model, name, cfg)
