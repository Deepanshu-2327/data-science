"""K-means (Lloyd's algorithm), K-means++ seeding and mini-batch K-means. NumPy only."""
from __future__ import annotations

import numpy as np


def squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(N, K) matrix of squared Euclidean distances from each point to each centroid."""
    return np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=-1)


def assignment_matrix(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """One-hot (N, K) matrix R with R[n, k] = 1 iff centroid k is nearest to x_n."""
    R = np.zeros((len(X), len(C)), dtype=int)
    R[np.arange(len(X)), np.argmin(squared_distances(X, C), axis=1)] = 1
    return R


def update_centroids(X: np.ndarray, assignments: np.ndarray, K: int) -> np.ndarray:
    """Mean of each cluster's points; an empty cluster is reset to the global mean.

    `assignments` may be a label vector (N,) or a one-hot matrix (N, K).
    """
    labels = assignments if assignments.ndim == 1 else np.argmax(assignments, axis=1)
    global_mean = X.mean(axis=0)
    return np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else global_mean for k in range(K)])


def distortion(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    """K-means objective J = sum_n ||x_n - c_{z_n}||^2."""
    return float(np.sum((X - C[labels]) ** 2))


def kmeans_plus_plus(X: np.ndarray, K: int, seed: int = 42) -> np.ndarray:
    """First centre uniform; each next centre drawn with probability proportional to D(x)^2."""
    rng = np.random.default_rng(seed)
    n = len(X)
    centres = [X[rng.integers(n)]]
    d2 = np.sum((X - centres[0]) ** 2, axis=1)
    for _ in range(1, K):
        total = d2.sum()
        # If every point already coincides with a centre, fall back to uniform sampling.
        idx = rng.choice(n, p=d2 / total) if total > 0 else rng.integers(n)
        centres.append(X[idx])
        d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))
    return np.array(centres, dtype=float)


def kmeans(X: np.ndarray, K: int, max_iters: int = 100, seed: int = 42, init: str = "kmeans++",
           init_centroids: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Lloyd's algorithm: alternate nearest-centroid assignment and mean update.

    Stops when assignments no longer change. Returns (labels, centroids,
    distortion_history); the history is non-increasing.
    """
    if init_centroids is not None:
        C = np.asarray(init_centroids, float).copy()
    elif init == "kmeans++":
        C = kmeans_plus_plus(X, K, seed)
    elif init == "random":
        C = X[np.random.default_rng(seed).choice(len(X), K, replace=False)].astype(float)
    else:
        raise ValueError(f"unknown init {init!r}")
    history, prev = [], None
    for _ in range(max_iters):
        labels = np.argmin(squared_distances(X, C), axis=1)
        history.append(distortion(X, C, labels))
        if prev is not None and np.array_equal(prev, labels):
            break
        prev = labels
        C = update_centroids(X, labels, K)
    return labels, C, history


def minibatch_update(X: np.ndarray, C: np.ndarray, batch: np.ndarray, counts: np.ndarray):
    """Sculley (2010): per-centre learning rate 1/v_k, points processed one at a time."""
    C, counts = C.astype(float).copy(), counts.copy()
    for x in X[batch]:
        k = int(np.argmin(np.sum((C - x) ** 2, axis=1)))
        counts[k] += 1
        C[k] += (x - C[k]) / counts[k]
    return C, counts


def minibatch_kmeans(X: np.ndarray, K: int, batch_size: int, max_iters: int = 200, seed: int = 42):
    """Mini-batch K-means. Returns (labels, centroids, distortion_history, counts)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].astype(float)
    counts = np.zeros(K, dtype=int)
    history = []
    for _ in range(max_iters):
        C, counts = minibatch_update(X, C, rng.choice(len(X), batch_size, replace=False), counts)
        labels = np.argmin(squared_distances(X, C), axis=1)
        history.append(distortion(X, C, labels))
    return labels, C, history, counts
