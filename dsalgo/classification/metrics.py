"""Confusion matrix, binary metrics, threshold selection and train-only standardisation."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    """Rows = actual classes[i], columns = predicted classes[j]."""
    classes = np.asarray(classes)
    return np.array([[np.sum((y_true == a) & (y_pred == p)) for p in classes] for a in classes], dtype=int)


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall, F1 for 0/1 labels; a zero denominator gives 0."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = len(y_true)
    return {"accuracy": float(np.mean(y_true == y_pred)) if n else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def select_f1_threshold(y_val, p_val, thresholds) -> tuple[float, np.ndarray]:
    """First threshold (in the given order) with the highest validation F1."""
    scores = np.array([binary_metrics(y_val, (p_val >= t).astype(int))["f1"] for t in thresholds])
    return float(thresholds[int(np.argmax(scores))]), scores


def standardize_train_apply(X_train, X_other):
    """Fit mean / population std on training rows only; constant columns get scale 1."""
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    return (X_train - mean) / scale, (X_other - mean) / scale, mean, scale
