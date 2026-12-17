"""K-nearest-neighbour classification and validation-based choice of K. NumPy only."""
from __future__ import annotations

import numpy as np


def knn_posterior(x, X_train, y_train, K, classes) -> np.ndarray:
    """Class fractions among the K nearest training rows (distance ties -> lower index)."""
    classes = np.unique(classes)
    order = np.argsort(np.sum((X_train - x) ** 2, axis=1), kind="stable")[:K]
    return np.array([np.mean(y_train[order] == c) for c in classes])


def knn_predict(X_train, y_train, X_query, K) -> tuple[np.ndarray, np.ndarray]:
    """(predictions, posteriors) for many queries at once; class ties -> smallest label."""
    classes = np.unique(y_train)
    d2 = np.sum(X_query ** 2, 1)[:, None] + np.sum(X_train ** 2, 1)[None, :] - 2 * X_query @ X_train.T
    nn = np.argsort(d2, axis=1, kind="stable")[:, :K]
    post = (y_train[nn][:, :, None] == classes[None, None, :]).mean(axis=1)
    return classes[np.argmax(post, axis=1)], post


def select_k(X_train, y_train, X_val, y_val, k_values) -> tuple[int, np.ndarray]:
    """Validation accuracy for each K; returns the first K with the best score."""
    acc = np.array([np.mean(knn_predict(X_train, y_train, X_val, k)[0] == y_val) for k in k_values])
    return int(k_values[int(np.argmax(acc))]), acc
