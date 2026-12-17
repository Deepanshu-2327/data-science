"""Polynomial least squares, ridge, and validation-based model selection. NumPy only."""
from __future__ import annotations

import numpy as np


def design_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns x^0, x^1, ..., x^degree (first column is the intercept)."""
    return np.asarray(x, float)[:, None] ** np.arange(degree + 1)[None, :]


def predict(Phi: np.ndarray, w: np.ndarray) -> np.ndarray:
    return Phi @ w


def mse(y: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y - y_pred) ** 2))


def ols(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via lstsq (SVD), never an explicit inverse."""
    return np.linalg.lstsq(Phi, y, rcond=None)[0]


def projection_diagnostics(Phi: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fitted values, residuals and max|Phi^T e|, which is ~0 when the normal equations hold."""
    w = ols(Phi, y)
    fitted = Phi @ w
    resid = y - fitted
    return fitted, resid, float(np.max(np.abs(Phi.T @ resid)))


def ridge(Phi: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Minimise ||y - Phi w||^2 + lam * sum_{j>=1} w_j^2 (intercept unpenalised)."""
    D = np.eye(Phi.shape[1])
    D[0, 0] = 0.0
    return np.linalg.solve(Phi.T @ Phi + lam * D, Phi.T @ y)


def split_indices(n: int, train_fraction: float, val_fraction: float, seed: int):
    perm = np.random.default_rng(seed).permutation(n)
    a, b = int(np.floor(n * train_fraction)), int(np.floor(n * val_fraction))
    return perm[:a], perm[a:a + b], perm[a + b:]


def standardize(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standardise every column except the first (intercept)."""
    out = np.asarray(X, float).copy()
    out[:, 1:] = (out[:, 1:] - out[:, 1:].mean(0)) / (out[:, 1:].std(0) + eps)
    return out


def select_degree(x_tr, y_tr, x_val, y_val, degrees) -> tuple[int, np.ndarray]:
    """Fit OLS on training data for each degree; pick the first with lowest validation MSE."""
    errs = np.array([mse(y_val, design_matrix(x_val, d) @ ols(design_matrix(x_tr, d), y_tr)) for d in degrees])
    return int(degrees[int(np.argmin(errs))]), errs


def select_ridge(x_tr, y_tr, x_val, y_val, degree, lambdas) -> tuple[float, np.ndarray]:
    """Fit ridge on training data for each lambda; pick the first with lowest validation MSE."""
    P, V = design_matrix(x_tr, degree), design_matrix(x_val, degree)
    errs = np.array([mse(y_val, V @ ridge(P, y_tr, lam)) for lam in lambdas])
    return float(lambdas[int(np.argmin(errs))]), errs


def learning_curve(x_tr, y_tr, x_val, y_val, degree, sizes, seed):
    """Train / validation MSE on nested prefixes of one fixed shuffle of the training set."""
    perm = np.random.default_rng(seed).permutation(len(x_tr))
    xs, ys = x_tr[perm], y_tr[perm]
    V = design_matrix(x_val, degree)
    tr, va = [], []
    for s in sizes:
        P = design_matrix(xs[:s], degree)
        w = ols(P, ys[:s])
        tr.append(mse(ys[:s], P @ w))
        va.append(mse(y_val, V @ w))
    return np.array(tr), np.array(va)
