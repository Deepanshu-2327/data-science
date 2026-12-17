"""Clustering features (N, LS, SS) and a single-pass, simplified BIRCH. NumPy only."""
from __future__ import annotations

import numpy as np

from .kmeans import kmeans


def cf_statistics(X: np.ndarray):
    """(N, LS, SS, centroid, RMS radius). SS is the scalar sum of squared norms."""
    N = len(X)
    LS = X.sum(axis=0).astype(float)
    SS = float(np.sum(X * X))
    centroid = LS / N
    radius = float(np.sqrt(np.mean(np.sum((X - centroid) ** 2, axis=1))))   # centred: no cancellation
    return N, LS, SS, centroid, radius


def _radius(N: int, LS: np.ndarray, SS: float) -> float:
    return float(np.sqrt(max(SS / N - float(LS @ LS) / N ** 2, 0.0)))


def birch(X: np.ndarray, K: int, threshold: float, seed: int = 42):
    """One scan builds leaf CF entries; K-means then clusters the leaf centroids.

    Each point joins its nearest leaf if the merged radius stays <= threshold,
    otherwise it starts a new leaf. CFs merge by adding (N, LS, SS), so a leaf
    never stores its points. Returns (labels, cf_counts, cf_centroids, cf_radii).
    """
    leaves: list[list] = []                        # [N, LS, SS]
    for x in X.astype(float):
        if leaves:
            cents = np.array([ls / n for n, ls, _ in leaves])
            j = int(np.argmin(np.sum((cents - x) ** 2, axis=1)))
            n, ls, ss = leaves[j]
            if _radius(n + 1, ls + x, ss + float(x @ x)) <= threshold:
                leaves[j] = [n + 1, ls + x, ss + float(x @ x)]
                continue
        leaves.append([1, x.copy(), float(x @ x)])
    counts = np.array([n for n, _, _ in leaves])
    cents = np.array([ls / n for n, ls, _ in leaves])
    radii = np.array([_radius(n, ls, ss) for n, ls, ss in leaves])
    leaf_labels, _, _ = kmeans(cents, min(K, len(cents)), seed=seed)
    nearest_leaf = np.argmin(np.sum((X[:, None, :] - cents[None, :, :]) ** 2, axis=-1), axis=1)
    return leaf_labels[nearest_leaf], counts, cents, radii
