"""Create an RGB view blended with relative inverse depth from Depth Pro."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps


def blend_inverse_depth(
    rgb: np.ndarray, depth: np.ndarray, strength: float
) -> np.ndarray:
    """Blend RGB with a relative inverse-depth map in which nearer is brighter."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("RGB must be a uint8 array with shape (height, width, 3).")
    if depth.shape != rgb.shape[:2]:
        raise ValueError("Depth and RGB must have the same height and width.")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Strength must be between 0 and 1.")

    depth = depth.astype(np.float64, copy=False)
    valid = np.isfinite(depth) & (depth > 0)
    if strength == 0 or not valid.any():
        return rgb.copy()

    # Scale by the nearest depth before inversion to keep values finite.
    distances = depth[valid]
    inverse = distances.min() / distances
    lo, hi = inverse.min(), inverse.max()
    if hi == lo:
        return rgb.copy()

    enhanced = rgb.copy()
    grey = (255 * (inverse - lo) / (hi - lo))[:, None]
    enhanced[valid] = np.rint((1 - strength) * rgb[valid] + strength * grey)
    return enhanced


class DepthEnhancer:
    """Load Depth Pro once and enhance a sequence of aligned hand crops."""

    def __init__(self, checkpoint: Path, device, strength: float):
        import torch

        source = Path(__file__).resolve().parents[1] / "third_party" / "depth_pro" / "src"
        sys.path.insert(0, str(source))
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

        if not 0 <= strength <= 1:
            raise ValueError("Strength must be between 0 and 1")
        config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(checkpoint.resolve(strict=True)))
        self.model, self.transform = depth_pro.create_model_and_transforms(
            config=config, device=torch.device(device), precision=torch.float32
        )
        self.model.eval().requires_grad_(False)
        self.strength = strength

    def __call__(self, image):
        import torch

        rgb = np.array(image.convert("RGB") if isinstance(image, Image.Image) else image, copy=True)
        with torch.inference_mode():
            depth = self.model.infer(self.transform(rgb), f_px=None)["depth"].float().cpu().numpy()
        expected = tuple(size for size in rgb.shape[:2] if size > 1)
        if depth.shape not in (rgb.shape[:2], expected):
            raise ValueError("Depth Pro returned a map with unexpected dimensions")
        return blend_inverse_depth(rgb, depth.reshape(rgb.shape[:2]), self.strength)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Input RGB image.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Depth Pro weights.")
    parser.add_argument("--output", type=Path, required=True, help="Output image file.")
    parser.add_argument("--strength", type=float, required=True, help="Blend weight in [0, 1].")
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda.")
    args = parser.parse_args()

    for path in (args.image, args.checkpoint):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
        if path.resolve() == args.output.resolve():
            parser.error("The output path must differ from the input and checkpoint paths.")
    if not 0 <= args.strength <= 1:
        parser.error("--strength must be between 0 and 1.")

    with Image.open(args.image) as image:
        rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    enhanced = DepthEnhancer(args.checkpoint, args.device, args.strength)(rgb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(enhanced).save(args.output)


if __name__ == "__main__":
    main()
