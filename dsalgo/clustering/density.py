"""DBSCAN: point types and full density-based clustering. NumPy only."""
from __future__ import annotations

from collections import deque

import numpy as np


def _neighbourhoods(X: np.ndarray, eps: float) -> list[np.ndarray]:
    D = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
    return [np.flatnonzero(row <= eps) for row in D]   # includes the point itself


def point_types(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """2 = core (>= min_pts neighbours, self included), 1 = border (near a core), 0 = noise."""
    nbrs = _neighbourhoods(X, eps)
    core = np.array([len(nb) >= min_pts for nb in nbrs])
    out = np.where(core, 2, 0)
    for i in np.flatnonzero(~core):
        if core[nbrs[i]].any():
            out[i] = 1
    return out


def dbscan(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """Labels 0..k-1 for clusters, -1 for noise.

    Clusters grow breadth-first from unvisited core points. A point first
    marked noise is claimed by the first cluster that reaches it (it becomes a
    border point) but is never expanded from.
    """
    nbrs = _neighbourhoods(X, eps)
    core = np.array([len(nb) >= min_pts for nb in nbrs])
    labels = np.full(len(X), -1)
    cluster = 0
    for i in range(len(X)):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cluster
        queue = deque(nbrs[i])
        while queue:
            j = queue.popleft()
            if labels[j] == -1:
                labels[j] = cluster
                if core[j]:
                    queue.extend(k for k in nbrs[j] if labels[k] == -1)
        cluster += 1
    return labels
