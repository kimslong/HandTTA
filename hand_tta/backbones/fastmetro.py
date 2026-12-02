"""Load the FastMETRO hand model and recover joints from its fine mesh."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .common import BackboneAdapter, CHAIN_ORDER, HandPrediction, asset, checkpoint_state, import_source


class MeshSampler(nn.Module):
    def __init__(self, path):
        super().__init__()
        from scipy.sparse import csr_matrix

        # The official mesh asset contains a serialised SciPy sparse matrix.
        with np.load(path, encoding="latin1", allow_pickle=True) as data:
            matrix = csr_matrix(data["U"][0], dtype=np.float32).toarray()
        if matrix.shape != (778, 195) or not np.isfinite(matrix).all():
            raise ValueError(f"Unexpected MANO upsampling matrix: {matrix.shape}")
        self.register_buffer("matrix", torch.from_numpy(matrix), persistent=False)

    def upsample(self, vertices):
        return self.matrix.to(vertices) @ vertices


class FastMetroAdapter(BackboneAdapter):
    def __init__(self, model, mano_model):
        super().__init__(model, "fastmetro", 224, (0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225), "xyz_regressor")
        self.mano = mano_model
        fingertips = torch.zeros(5, 778)
        fingertips[torch.arange(5), [745, 317, 445, 556, 673]] = 1
        joint_regressor = torch.cat((mano_model.J_regressor, fingertips), dim=0)[CHAIN_ORDER]
        self.register_buffer("joint_regressor", joint_regressor, persistent=False)

    def forward_raw(self, images):
        return self.model(images)

    def decode(self, raw, features):
        vertices = raw["pred_3d_vertices_fine"].float()
        joints = self.joint_regressor @ vertices
        wrist = joints[:, :1]
        joints = joints - wrist
        camera = raw["pred_cam"].float()[:, None, :]
        uv = (1 + camera[..., :1] * (joints[..., :2] + camera[..., 1:])) * (self.resolution / 2)
        return HandPrediction(joints, uv, vertices - wrist, features, raw)


def load_fastmetro(config):
    from smplx import MANO

    checkpoint = asset(config, "checkpoint")
    source_dir = asset(config, "source_dir", directory=True)
    data_dir = asset(config, "assets_dir", directory=True)
    hrnet_yaml = asset(config, "model_config")
    mano_path = asset(config, "mano_dir", directory=True) / "MANO_RIGHT.pkl"
    if not mano_path.is_file():
        raise FileNotFoundError(f"Missing right-hand MANO template: {mano_path}")
    for filename in ("mano_downsampling.npz", "mano_195_adjmat_indices.pt",
                     "mano_195_adjmat_values.pt", "mano_195_adjmat_size.pt"):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(f"Missing FastMETRO mesh asset: {data_dir / filename}")

    import_source("src", source_dir)
    hrnet_config = import_module("src.modeling.hrnet.config")
    hrnet = import_module("src.modeling.hrnet.hrnet_cls_net_featmaps").HighResolutionNet
    network = import_module("src.modeling.model").FastMETRO_Hand_Network
    cfg = hrnet_config.config.clone()
    hrnet_config.update_config(cfg, str(hrnet_yaml))
    # Architecture of the released FastMETRO-L-H64 checkpoint.
    args = SimpleNamespace(model_name="FastMETRO-L", model_dim_1=512, model_dim_2=128,
                           feedforward_dim_1=2048, feedforward_dim_2=512,
                           conv_1x1_dim=2048, transformer_dropout=0.1, transformer_nhead=8,
                           pos_type="sine")
    model = network(args, hrnet(cfg), MeshSampler(data_dir / "mano_downsampling.npz"), assets_dir=data_dir)
    model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    mano = MANO(str(mano_path), is_rhand=True, use_pca=False, create_betas=False,
                create_global_orient=False, create_hand_pose=False, create_transl=False)
    return FastMetroAdapter(model, mano)
