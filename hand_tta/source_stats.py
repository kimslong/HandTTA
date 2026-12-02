"""Fit source feature statistics with centred principal component analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def fit_statistics(features: np.ndarray, rank: int) -> dict[str, np.ndarray]:
    """Return the mean, PCA basis and population variances for an [N, D] array."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or min(features.shape) < 1 or features.shape[0] < 2:
        raise ValueError("Expected at least two feature vectors in an [N, D] array.")
    if not np.isfinite(features).all():
        raise ValueError("Source features must be finite.")
    if not 1 <= rank <= min(features.shape[0] - 1, features.shape[1]):
        raise ValueError("Rank must be between 1 and min(N - 1, D).")

    mean = features.mean(axis=0)
    centred = features - mean
    _, singular, axes = np.linalg.svd(centred, full_matrices=False)
    tol = np.finfo(singular.dtype).eps * max(centred.shape) * singular[0]
    if singular[rank - 1] <= tol:
        raise ValueError("Requested rank exceeds the numerical rank of the centred features.")
    eigenvalues = singular**2 / len(features)
    return {
        "mean": mean,
        "basis": axes[:rank].T.copy(),
        "variance": eigenvalues[:rank].copy(),
        "full_variance": centred.var(axis=0),
        "retained_variance_fraction": np.asarray(eigenvalues[:rank].sum() / eigenvalues.sum()),
        "sample_count": np.asarray(len(features)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="NPZ with an [N, D] features array.")
    parser.add_argument("--rank", type=int, required=True, help="Number of principal components to keep.")
    parser.add_argument("--output", type=Path, required=True, help="Output statistics NPZ.")
    args = parser.parse_args()
    if args.features.resolve() == args.output.resolve():
        parser.error("The output must differ from the input archive.")
    with np.load(args.features, allow_pickle=False) as archive:
        statistics = fit_statistics(archive["features"], args.rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **statistics)


if __name__ == "__main__":
    main()
