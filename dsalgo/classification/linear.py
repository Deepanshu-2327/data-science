"""Logistic regression (gradient descent), softmax loss, SVM objective and RBF kernel. NumPy only."""
from __future__ import annotations

import numpy as np


def stable_sigmoid(z) -> np.ndarray:
    """Branch on sign so exp() is only ever taken of a non-positive number."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_cross_entropy(y, p) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logistic_gradient(X, y, w, l2: float = 0.0) -> np.ndarray:
    """Gradient of mean cross-entropy + (l2/2)||w[1:]||^2 (intercept not penalised)."""
    reg = l2 * w
    reg[0] = 0.0
    return X.T @ (stable_sigmoid(X @ w) - y) / len(X) + reg


def logistic_hessian(X, w, l2: float = 0.0) -> np.ndarray:
    p = stable_sigmoid(X @ w)
    D = l2 * np.eye(X.shape[1])
    D[0, 0] = 0.0
    return X.T @ ((p * (1 - p))[:, None] * X) / len(X) + D


def _mean_logistic_loss(X, y, w) -> float:
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z))


def logistic_gradient_descent(X, y, learning_rate: float = 0.1, max_steps: int = 500, tol: float = 1e-6):
    """Batch gradient descent from w = 0 on mean binary cross-entropy.

    X must include a leading column of ones. Stops before an update once
    ||grad|| <= tol. Returns (w, loss_history) with the loss before the first
    update and after each one.
    """
    w = np.zeros(X.shape[1])
    history = [_mean_logistic_loss(X, y, w)]
    for _ in range(max_steps):
        g = X.T @ (stable_sigmoid(X @ w) - y) / len(X)
        if np.linalg.norm(g) <= tol:
            break
        w = w - learning_rate * g
        history.append(_mean_logistic_loss(X, y, w))
    return w, np.array(history)


def softmax_loss_probabilities(X, W, t) -> tuple[float, np.ndarray]:
    """Mean multiclass cross-entropy via log-sum-exp, plus row-normalised probabilities."""
    Z = X @ W
    Z = Z - Z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(Z).sum(axis=1))
    return float(np.mean(lse - Z[np.arange(len(t)), t])), np.exp(Z - lse[:, None])


def svm_primal_objective(X, y_pm1, w, b, C) -> tuple[float, float]:
    """(sum of hinge losses, ||w||^2 / 2 + C * sum of hinge losses)."""
    hinge = float(np.maximum(0.0, 1.0 - y_pm1 * (X @ w + b)).sum())
    return hinge, float(0.5 * w @ w + C * hinge)


def rbf_kernel(X, Z, gamma) -> np.ndarray:
    d2 = np.sum(X ** 2, 1)[:, None] + np.sum(Z ** 2, 1)[None, :] - 2 * X @ Z.T
    return np.exp(-gamma * np.maximum(d2, 0.0))
