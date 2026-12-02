"""Compute an anatomical descriptor from wrist-first joints and MANO vertices."""

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


class RegionSelectors:
    def __init__(
        self,
        palm: torch.Tensor,
        thumb: torch.Tensor,
        index: torch.Tensor,
        middle: torch.Tensor,
        ring: torch.Tensor,
        pinky: torch.Tensor,
    ):
        self.palm = palm
        self.thumb = thumb
        self.index = index
        self.middle = middle
        self.ring = ring
        self.pinky = pinky


PALM_RANGES: Sequence[Tuple[int, int]] = [
    (0, 10),
    (24, 27),
    (31, 40),
    (60, 70),
    (75, 77),
    (93, 99),
    (111, 120),
    (146, 150),
    (604, 608),
    (769, 777),
    (240, 244),
]

FINGER_JOINT_MAP = {
    "thumb": [1, [2, 3], 4],
    "index": [5, [6, 7], 8],
    "middle": [9, [10, 11], 12],
    "ring": [13, [14, 15], 16],
    "pinky": [17, [18, 19], 20],
}

TIP_INDICES = torch.tensor([4, 8, 12, 16, 20], dtype=torch.long)
ROOT_INDICES = torch.tensor([1, 5, 9, 13, 17], dtype=torch.long)
EPS = 1e-8


def prepare_region_selectors(lbs_weights: torch.Tensor) -> RegionSelectors:
    device = lbs_weights.device
    thumb = torch.nonzero(lbs_weights[:, 15] > 0.5, as_tuple=False).squeeze(-1)
    index = torch.nonzero((lbs_weights[:, 2] > 0.5) | (lbs_weights[:, 3] > 0.5), as_tuple=False).squeeze(-1)
    middle = torch.nonzero((lbs_weights[:, 5] > 0.5) | (lbs_weights[:, 6] > 0.5), as_tuple=False).squeeze(-1)
    ring = torch.nonzero((lbs_weights[:, 11] > 0.5) | (lbs_weights[:, 12] > 0.5), as_tuple=False).squeeze(-1)
    pinky = torch.nonzero((lbs_weights[:, 8] > 0.5) | (lbs_weights[:, 9] > 0.5), as_tuple=False).squeeze(-1)
    palm_indices = [torch.arange(start, end + 1, dtype=torch.long, device=device) for start, end in PALM_RANGES]
    palm = torch.unique(torch.cat(palm_indices, dim=0))
    return RegionSelectors(palm, thumb, index, middle, ring, pinky)


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    tris = vertices[:, faces, :]
    v0, v1, v2 = tris[:, :, 0, :], tris[:, :, 1, :], tris[:, :, 2, :]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    face_areas = torch.linalg.norm(face_normals, dim=-1, keepdim=True) + EPS
    weighted = F.normalize(face_normals, dim=-1, eps=EPS) * (0.5 * face_areas)
    normals = torch.zeros_like(vertices)
    for corner in range(3):
        idx = faces[:, corner].view(1, -1, 1).expand(vertices.shape[0], -1, 3)
        normals.scatter_add_(1, idx, weighted)
    return F.normalize(normals, dim=-1, eps=EPS)


def compute_joint_chain_features(keypoints: torch.Tensor) -> torch.Tensor:
    feats = []
    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        root_idx, mids, tip_idx = FINGER_JOINT_MAP[finger]
        root = keypoints[:, root_idx]
        mid1 = keypoints[:, mids[0]]
        mid2 = keypoints[:, mids[1]]
        tip = keypoints[:, tip_idx]

        vec1 = F.normalize(mid2 - mid1, dim=-1, eps=EPS)
        vec2 = F.normalize(tip - mid2, dim=-1, eps=EPS)
        angle = (vec1 * vec2).sum(dim=-1)

        proximal = torch.linalg.norm(mid1 - root, dim=-1)
        middle_len = torch.linalg.norm(mid2 - mid1, dim=-1) + EPS
        ratio = proximal / middle_len

        tip_root = torch.linalg.norm(tip - root, dim=-1)
        chain_len = (
            torch.linalg.norm(mid1 - root, dim=-1)
            + torch.linalg.norm(mid2 - mid1, dim=-1)
            + torch.linalg.norm(tip - mid2, dim=-1)
        )
        straight_len = torch.linalg.norm(tip - root, dim=-1) + EPS
        straightness = chain_len / straight_len

        feats.extend([angle, ratio, tip_root, straightness])
    return torch.stack(feats, dim=-1)


def compute_cross_finger_features(
    keypoints: torch.Tensor,
    vertices: torch.Tensor,
    vertex_normals: torch.Tensor,
    selectors: RegionSelectors,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    wrist = keypoints[:, 0]
    tips = keypoints.index_select(1, TIP_INDICES.to(keypoints.device))
    thumb_tip, index_tip, middle_tip = tips[:, 0], tips[:, 1], tips[:, 2]

    palm_vertices = vertices.index_select(1, selectors.palm)
    palm_center = palm_vertices.mean(dim=1)
    palm_dir = F.normalize(palm_center - wrist, dim=-1, eps=EPS)

    thumb_index = torch.linalg.norm(thumb_tip - index_tip, dim=-1)
    thumb_middle = torch.linalg.norm(thumb_tip - middle_tip, dim=-1)

    wrist_to_tips = torch.linalg.norm(tips - wrist.unsqueeze(1), dim=-1)
    wrist_tip_max = wrist_to_tips.max(dim=1).values
    wrist_tip_mean = wrist_to_tips.mean(dim=1)

    roots = keypoints.index_select(1, ROOT_INDICES.to(keypoints.device))
    root_dists = torch.linalg.norm(roots - palm_center.unsqueeze(1), dim=-1)
    spread_std = torch.std(root_dists, dim=1, unbiased=False)

    thumb_root = keypoints[:, 1]
    index_root = keypoints[:, 5]
    thumb_palm_ratio = torch.linalg.norm(thumb_root - palm_center, dim=-1) / (
        torch.linalg.norm(index_root - palm_center, dim=-1) + EPS
    )

    tips_centered = tips - tips.mean(dim=1, keepdim=True)
    cov = torch.matmul(tips_centered.transpose(1, 2), tips_centered) / (tips.shape[1] - 1 + EPS)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    min_idx = torch.argmin(eigvals, dim=-1)
    plane_normals = torch.gather(
        eigvecs,
        2,
        min_idx.view(-1, 1, 1).expand(-1, eigvecs.shape[1], 1),
    ).squeeze(-1)
    plane_normals = F.normalize(plane_normals, dim=-1, eps=EPS)
    plane_alignment = (plane_normals * palm_dir).sum(dim=-1).abs()

    feats = torch.stack(
        [
            thumb_index,
            thumb_middle,
            wrist_tip_max,
            wrist_tip_mean,
            palm_dir[:, 0],
            palm_dir[:, 1],
            palm_dir[:, 2],
            spread_std,
            thumb_palm_ratio,
            plane_alignment,
        ],
        dim=-1,
    )

    region_vertices = {
        "palm": palm_vertices,
        "thumb": vertices.index_select(1, selectors.thumb),
        "index": vertices.index_select(1, selectors.index),
        "middle": vertices.index_select(1, selectors.middle),
    }
    region_normals = {
        "palm": vertex_normals.index_select(1, selectors.palm),
        "thumb": vertex_normals.index_select(1, selectors.thumb),
        "index": vertex_normals.index_select(1, selectors.index),
        "middle": vertex_normals.index_select(1, selectors.middle),
    }
    return feats, palm_center, {"vertices": region_vertices, "normals": region_normals}


def compute_region_features(
    region_vertices: Dict[str, torch.Tensor],
    region_normals: Dict[str, torch.Tensor],
    palm_dir: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
    feature_list = []
    summaries = {}
    for name in ["palm", "thumb", "index", "middle"]:
        verts = region_vertices[name]
        normals = region_normals[name]
        coord_std = torch.std(verts, dim=1, unbiased=False)
        coord_std_max = coord_std.max(dim=-1).values
        mean_normal = F.normalize(normals.mean(dim=1), dim=-1, eps=EPS)
        cosines = F.cosine_similarity(normals, mean_normal.unsqueeze(1), dim=-1)
        variance = torch.var(cosines, dim=1, unbiased=False)
        alignment = (mean_normal * palm_dir).sum(dim=-1)
        feature_list.extend([coord_std_max, variance, alignment])
        summaries[name] = {"center": verts.mean(dim=1), "normal": mean_normal}
    return torch.stack(feature_list, dim=-1), summaries


def compute_inter_region_features(region_stats: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
    thumb_center = region_stats["thumb"]["center"]
    index_center = region_stats["index"]["center"]
    middle_center = region_stats["middle"]["center"]
    palm_center = region_stats["palm"]["center"]

    thumb_index = torch.linalg.norm(thumb_center - index_center, dim=-1)
    thumb_palm = torch.linalg.norm(thumb_center - palm_center, dim=-1)
    index_middle = torch.linalg.norm(index_center - middle_center, dim=-1)
    palm_index = torch.linalg.norm(palm_center - index_center, dim=-1)
    palm_middle = torch.linalg.norm(palm_center - middle_center, dim=-1)

    thumb_normal = region_stats["thumb"]["normal"]
    index_normal = region_stats["index"]["normal"]
    middle_normal = region_stats["middle"]["normal"]
    palm_normal = region_stats["palm"]["normal"]

    thumb_index_angle = (thumb_normal * index_normal).sum(dim=-1)
    thumb_palm_angle = (thumb_normal * palm_normal).sum(dim=-1)
    index_middle_angle = (index_normal * middle_normal).sum(dim=-1)

    height_diff_1 = index_center[:, 2] - thumb_center[:, 2]
    height_diff_2 = middle_center[:, 2] - index_center[:, 2]

    return torch.stack(
        [
            thumb_index,
            thumb_palm,
            index_middle,
            palm_index,
            palm_middle,
            thumb_index_angle,
            thumb_palm_angle,
            index_middle_angle,
            height_diff_1,
            height_diff_2,
        ],
        dim=-1,
    )


def compute_structural_encoding(
    keypoints: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    selectors: RegionSelectors,
) -> torch.Tensor:
    joint_feats = compute_joint_chain_features(keypoints)
    vertex_normals = compute_vertex_normals(vertices, faces)
    cross_feats, palm_center, region_data = compute_cross_finger_features(keypoints, vertices, vertex_normals, selectors)
    palm_dir = F.normalize(palm_center - keypoints[:, 0], dim=-1, eps=EPS)
    region_feats, region_stats = compute_region_features(region_data["vertices"], region_data["normals"], palm_dir)
    inter_feats = compute_inter_region_features(region_stats)
    return torch.cat([joint_feats, cross_feats, region_feats, inter_feats], dim=-1)


class StructuralDescriptor:
    def __init__(self, faces, lbs_weights, device):
        self.faces = torch.as_tensor(faces, dtype=torch.long, device=device)
        self.selectors = prepare_region_selectors(torch.as_tensor(lbs_weights, device=device).float())
        if any(not getattr(self.selectors, region).numel() for region in ('palm', 'thumb', 'index', 'middle')):
            raise ValueError("The MANO topology has empty descriptor regions")

    def __call__(self, prediction):
        return self.encode(prediction.joints_3d, prediction.vertices)

    def encode(self, joints, vertices):
        if joints.shape != (len(joints), 21, 3) or vertices.shape != (len(joints), 778, 3):
            raise ValueError("Expected 21 wrist-first joints and 778 MANO vertices per sample")
        output = compute_structural_encoding(joints.float(), vertices.float(), self.faces, self.selectors)
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite structural descriptor")
        return output
