"""Agglomerative clustering with Lance-Williams proximity updates. NumPy only."""
from __future__ import annotations

import numpy as np


def _cross_distances(X, labels, a, b):
    A, B = X[labels == a], X[labels == b]
    return np.sqrt(np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1))


def single_linkage(X, labels, a, b) -> float:
    return float(_cross_distances(X, labels, a, b).min())


def complete_linkage(X, labels, a, b) -> float:
    return float(_cross_distances(X, labels, a, b).max())


def average_linkage(X, labels, a, b) -> float:
    return float(_cross_distances(X, labels, a, b).mean())


def lance_williams(d_ac: float, d_bc: float, d_ab: float, n_a: int, n_b: int, n_c: int, linkage: str) -> float:
    """Distance from the merged cluster A u B to C, without revisiting the points.

    Ward inputs and output are on the squared-dissimilarity scale.
    """
    if linkage == "single":
        return float(0.5 * d_ac + 0.5 * d_bc - 0.5 * abs(d_ac - d_bc))
    if linkage == "complete":
        return float(0.5 * d_ac + 0.5 * d_bc + 0.5 * abs(d_ac - d_bc))
    if linkage == "average":
        return float((n_a * d_ac + n_b * d_bc) / (n_a + n_b))
    if linkage == "ward":
        T = n_a + n_b + n_c
        return float(((n_a + n_c) * d_ac + (n_b + n_c) * d_bc - n_c * d_ab) / T)
    raise ValueError(f"unsupported linkage {linkage!r}")


def clusters_at_cut(merge_heights: np.ndarray, cut: float) -> int:
    """Number of clusters left after applying every merge at height <= cut."""
    return len(merge_heights) + 1 - int(np.sum(np.asarray(merge_heights) <= cut))


def agglomerative(X: np.ndarray, K: int, linkage: str = "average"):
    """Merge the closest pair of clusters until K remain.

    Inter-cluster distances live in a dictionary keyed by cluster-id pairs and
    are updated with Lance-Williams after each merge, so points are never
    revisited. New clusters get ids n, n+1, ... (SciPy convention). Returns
    (labels, merge_history) with history rows (cluster_a, cluster_b, distance, merged_size).
    O(n^2) memory and O(n^3) time: fine for a few hundred points.
    """
    if linkage not in ("single", "complete", "average"):
        raise ValueError(f"unsupported linkage {linkage!r}")
    n = len(X)
    D = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
    members = {i: [i] for i in range(n)}
    dist = {(i, j): D[i, j] for i in range(n) for j in range(i + 1, n)}
    history, next_id = [], n
    while len(members) > K:
        (a, b), d_ab = min(dist.items(), key=lambda kv: kv[1])
        na, nb = len(members[a]), len(members[b])
        history.append((a, b, float(d_ab), na + nb))
        del dist[(a, b)]
        for c in members:
            if c in (a, b):
                continue
            d_ac = dist.pop((min(a, c), max(a, c)))
            d_bc = dist.pop((min(b, c), max(b, c)))
            dist[(c, next_id)] = lance_williams(d_ac, d_bc, d_ab, na, nb, len(members[c]), linkage)
        members[next_id] = members.pop(a) + members.pop(b)
        next_id += 1
    labels = np.empty(n, dtype=int)
    for new, cid in enumerate(sorted(members)):
        labels[members[cid]] = new
    return labels, history
