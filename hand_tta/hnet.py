"""Train a configurable feature-to-descriptor regressor on paired source arrays."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.update(features)


class DescriptorRegressor(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, hidden_dim: int, depth: int, dropout: float
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(*(ResidualBlock(hidden_dim, dropout) for _ in range(depth)))
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.register_buffer("descriptor_mean", torch.zeros(output_dim))
        self.register_buffer("descriptor_scale", torch.ones(output_dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict standardised descriptors for the training objective."""
        return self.output_projection(self.blocks(self.input_projection(features)))

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """Return descriptors in the units supplied in the source arrays."""
        return self(features) * self.descriptor_scale + self.descriptor_mean


def load_pairs(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(path, allow_pickle=False) as archive:
        if not {"features", "descriptors"} <= set(archive.files):
            raise ValueError(f"{path} must contain features and descriptors arrays")
        features = np.asarray(archive["features"], dtype=np.float32)
        descriptors = np.asarray(archive["descriptors"], dtype=np.float32)
    if features.ndim != 2 or descriptors.ndim != 2:
        raise ValueError(f"{path} must contain 2-D arrays")
    if min(*features.shape, *descriptors.shape) < 1 or len(features) != len(descriptors):
        raise ValueError(f"{path} must contain non-empty paired arrays with the same row count")
    if not np.isfinite(features).all() or not np.isfinite(descriptors).all():
        raise ValueError(f"{path} contains non-finite values")
    return torch.from_numpy(features), torch.from_numpy(descriptors)


def squared_error(
    model: DescriptorRegressor, features: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    standardised = (targets - model.descriptor_mean) / model.descriptor_scale
    return (model(features) - standardised).square()


@torch.inference_mode()
def validation_mse(
    model: DescriptorRegressor, batches: DataLoader, device: torch.device
) -> float:
    model.eval()
    total_error = 0.0
    n_values = 0
    for features, targets in batches:
        error = squared_error(model, features.to(device), targets.to(device))
        total_error += error.sum(dtype=torch.float64).item()
        n_values += error.numel()
    return total_error / n_values


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    features, descriptors = load_pairs(args.train)
    val_features, val_descriptors = load_pairs(args.validation)
    if features.shape[1] != val_features.shape[1] or descriptors.shape[1] != val_descriptors.shape[1]:
        raise ValueError("Training and validation must use the same feature and descriptor dimensions")

    config = dict(
        input_dim=features.shape[1], output_dim=descriptors.shape[1],
        hidden_dim=args.hidden_dim, depth=args.depth, dropout=args.dropout,
    )
    model = DescriptorRegressor(**config)
    mean = descriptors.double().mean(dim=0).float()
    scale = descriptors.double().std(dim=0, unbiased=False).float()
    model.descriptor_mean.copy_(mean)
    model.descriptor_scale.copy_(torch.where(scale > 0, scale, 1.0))
    model.to(device)

    train_batches = DataLoader(
        TensorDataset(features, descriptors), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_batches = DataLoader(TensorDataset(val_features, val_descriptors), batch_size=args.batch_size)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_mse = math.inf
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_features, batch_targets in train_batches:
            optimiser.zero_grad(set_to_none=True)
            loss = squared_error(model, batch_features.to(device), batch_targets.to(device)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            loss.backward()
            optimiser.step()
        mse = validation_mse(model, val_batches, device)
        if not math.isfinite(mse):
            raise FloatingPointError(f"Non-finite validation loss in epoch {epoch}")
        if mse < best_mse:
            best_mse = mse
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"Epoch {epoch}: validation MSE = {mse:.6g}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": config, "model_state": best_state, "validation_mse": best_mse}, args.output)
    print(f"Saved descriptor regressor to {args.output}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train H-Net on paired source features and descriptors.")
    parser.add_argument("--train", type=Path, required=True, help="Training NPZ with features and descriptors")
    parser.add_argument("--validation", type=Path, required=True, help="Held-out NPZ with the same array keys")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint output path")
    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True, help="Number of residual blocks in the regressor")
    parser.add_argument("--dropout", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    args = parser.parse_args(argv)
    if min(args.hidden_dim, args.depth, args.epochs, args.batch_size) < 1:
        parser.error("hidden-dim, depth, epochs and batch-size must be positive")
    if not (0 <= args.dropout < 1):
        parser.error("dropout must be in [0, 1)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and non-negative")
    if args.seed < 0 or args.seed >= 2**63:
        parser.error("seed must be in [0, 2**63)")
    if args.train.resolve() == args.validation.resolve():
        parser.error("training and validation must use separate archives")
    if args.output.resolve() in {args.train.resolve(), args.validation.resolve()}:
        parser.error("output must differ from the input archives")
    return args


if __name__ == "__main__":
    train(parse_args())
