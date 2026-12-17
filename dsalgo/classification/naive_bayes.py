"""Gaussian and Bernoulli naive Bayes, computed in log space. NumPy only."""
from __future__ import annotations

import numpy as np

VAR_FLOOR = 1e-9


def gaussian_log_likelihood(x, mean, var) -> float:
    var = np.maximum(var, VAR_FLOOR)
    return float(np.sum(-0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mean) ** 2 / var))


def gaussian_parameters(X, y) -> dict[str, np.ndarray]:
    """Empirical priors, class means and population variances (floored at 1e-9)."""
    classes = np.unique(y)
    return {"classes": classes,
            "prior": np.array([np.mean(y == c) for c in classes]),
            "mean": np.array([X[y == c].mean(0) for c in classes]),
            "var": np.maximum(np.array([X[y == c].var(0) for c in classes]), VAR_FLOOR)}


def bernoulli_parameters(X, y, alpha: float = 1.0) -> dict[str, np.ndarray]:
    """P(feature = 1 | class) with Laplace smoothing: (N_cj + a) / (N_c + 2a)."""
    classes = np.unique(y)
    return {"classes": classes,
            "prior": np.array([np.mean(y == c) for c in classes]),
            "prob": np.array([(X[y == c].sum(0) + alpha) / ((y == c).sum() + 2 * alpha) for c in classes])}


def naive_bayes_predict(X_train, y_train, X_query, kind: str = "gaussian", alpha: float = 1.0):
    """Log prior + summed per-feature log likelihood, normalised with a max-shift.

    Bernoulli scores include absent features through log(1 - p).
    Returns (predictions, posteriors, classes).
    """
    if kind == "gaussian":
        p = gaussian_parameters(X_train, y_train)
        ll = (-0.5 * np.log(2 * np.pi * p["var"])[None]
              - 0.5 * (X_query[:, None, :] - p["mean"][None]) ** 2 / p["var"][None]).sum(-1)
    elif kind == "bernoulli":
        p = bernoulli_parameters(X_train, y_train, alpha)
        ll = X_query @ np.log(p["prob"]).T + (1 - X_query) @ np.log(1 - p["prob"]).T
    else:
        raise ValueError(f"unknown kind {kind!r}")
    scores = ll + np.log(p["prior"])[None]
    scores -= scores.max(axis=1, keepdims=True)
    post = np.exp(scores)
    post /= post.sum(axis=1, keepdims=True)
    return p["classes"][np.argmax(post, axis=1)], post, p["classes"]
