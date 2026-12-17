"""Principal component projection via SVD. NumPy only."""
from __future__ import annotations

import numpy as np


def pca(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Coordinates of the centred data on the top principal directions (no standardisation)."""
    n, d = X.shape
    if not (isinstance(n_components, (int, np.integer)) and 1 <= n_components <= min(n, d)):
        raise ValueError("n_components must be an integer in [1, min(N, D)]")
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:n_components].T


def explained_variance_ratio(X: np.ndarray) -> np.ndarray:
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    return s ** 2 / np.sum(s ** 2)
