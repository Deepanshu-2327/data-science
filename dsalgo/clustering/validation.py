"""Internal (silhouette) and external (purity, NMI, Rand) clustering validation. NumPy only."""
from __future__ import annotations

import numpy as np


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette with Euclidean distance. Singletons score 0; one cluster gives 0.

    Every label (including -1) is treated as an ordinary cluster.
    """
    clusters = np.unique(labels)
    if len(clusters) <= 1:
        return 0.0
    D = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])
        if max(a, b) > 0:
            s[i] = (b - a) / max(a, b)
    return float(s.mean())


def contingency(labels_pred: np.ndarray, labels_true: np.ndarray) -> np.ndarray:
    """Rows = predicted clusters, columns = true classes."""
    p, pi = np.unique(labels_pred, return_inverse=True)
    t, ti = np.unique(labels_true, return_inverse=True)
    M = np.zeros((len(p), len(t)), dtype=int)
    np.add.at(M, (pi, ti), 1)
    return M


def purity(M: np.ndarray) -> float:
    total = M.sum()
    return 0.0 if total == 0 else float(M.max(axis=1).sum() / total)


def nmi(M: np.ndarray) -> float:
    """I(C;Y) / sqrt(H(C) H(Y)), natural logs."""
    N = M.sum()
    if N == 0:
        return 0.0
    P = M / N
    pc, py = P.sum(1), P.sum(0)
    nz = P > 0
    mi = float(np.sum(P[nz] * np.log(P[nz] / np.outer(pc, py)[nz])))
    hc = -float(np.sum(pc[pc > 0] * np.log(pc[pc > 0])))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0])))
    if hc == 0 and hy == 0:
        return 1.0
    if hc == 0 or hy == 0:
        return 0.0
    return float(np.clip(mi / np.sqrt(hc * hy), 0.0, 1.0))


def rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Fraction of unordered pairs on which the two partitions agree."""
    n = len(labels_true)
    if n < 2:
        return 1.0
    iu = np.triu_indices(n, 1)
    same_t = (labels_true[:, None] == labels_true[None, :])[iu]
    same_p = (labels_pred[:, None] == labels_pred[None, :])[iu]
    return float(np.mean(same_t == same_p))
