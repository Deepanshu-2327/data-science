"""Greedy Gini decision tree, bootstrap / out-of-bag sampling and a random forest."""
from __future__ import annotations

import numpy as np


def node_impurities(class_counts) -> tuple[float, float]:
    """(Gini, base-2 entropy) of a node's class counts."""
    counts = np.asarray(class_counts, float)
    total = counts.sum()
    if total == 0:
        return 0.0, 0.0
    p = counts / total
    nz = p[p > 0]
    return float(1 - np.sum(p ** 2)), float(-np.sum(nz * np.log2(nz)))


def _gini(y) -> float:
    _, counts = np.unique(y, return_counts=True)
    return node_impurities(counts)[0]


def best_gini_split(X, y) -> tuple[int | None, float | None, float]:
    """Best single question 'x_j <= t?' over all features and midpoints.

    Features are tried in index order and midpoints in increasing order; a
    candidate must beat the current best by more than 1e-12, so ties keep the
    first. Returns (None, None, 0.0) if nothing reduces impurity.
    """
    n = len(y)
    parent = _gini(y)
    best = (None, None, 0.0)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for t in (values[:-1] + values[1:]) / 2:
            left = X[:, j] <= t
            child = (left.sum() * _gini(y[left]) + (~left).sum() * _gini(y[~left])) / n
            gain = parent - child
            if gain > 1e-12 and gain - best[2] > 1e-12:
                best = (int(j), float(t), float(gain))
    return best


def _majority(y) -> int:
    classes, counts = np.unique(y, return_counts=True)
    return int(classes[np.argmax(counts)])            # ties -> smallest label


def decision_tree(X_train, y_train, X_query, max_depth: int = 4, min_samples_split: int = 2):
    """Grow a tree recursively; nodes are dicts. Returns (tree, predictions)."""

    def grow(X, y, depth):
        node = {"prediction": _majority(y)}
        if depth >= max_depth or len(y) < min_samples_split or len(np.unique(y)) == 1:
            return node
        j, t, _ = best_gini_split(X, y)
        if j is None:
            return node
        left = X[:, j] <= t
        node.update(feature=j, threshold=t, left=grow(X[left], y[left], depth + 1),
                    right=grow(X[~left], y[~left], depth + 1))
        return node

    def route(x, node):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["prediction"]

    tree = grow(X_train, y_train, 0)
    return tree, np.array([route(x, tree) for x in X_query], dtype=int)


def bootstrap_oob(n_samples: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """n draws with replacement, plus the sorted indices that were never drawn."""
    boot = np.random.default_rng(seed).integers(0, n_samples, n_samples)
    return boot, np.setdiff1d(np.arange(n_samples), boot)


def majority_vote(predictions, classes) -> np.ndarray:
    """Column-wise vote over an (n_models, n_queries) matrix; ties -> smallest class."""
    classes = np.unique(classes)
    counts = (predictions[:, :, None] == classes[None, None, :]).sum(axis=0)
    return classes[np.argmax(counts, axis=1)]


def random_forest_oob(X, y, X_query, n_estimators: int = 30, max_depth=None, max_features=None, seed: int = 42) -> dict:
    """Bagging + per-split feature sampling, with out-of-bag bookkeeping done here.

    scikit-learn's DecisionTreeClassifier is the base learner (allowed by the
    course for this task); bootstrap sampling, voting and OOB evaluation are
    implemented in this function.
    """
    from sklearn.tree import DecisionTreeClassifier

    n, d = X.shape
    classes = np.unique(y)
    rng = np.random.default_rng(seed)
    max_features = max(1, int(np.sqrt(d))) if max_features is None else max_features
    votes = np.empty((n_estimators, len(X_query)), dtype=int)
    oob_counts = np.zeros((n, len(classes)), dtype=int)
    for b in range(n_estimators):
        boot_seed, tree_seed = rng.integers(0, 2 ** 31 - 1), rng.integers(0, 2 ** 31 - 1)
        boot, oob = bootstrap_oob(n, int(boot_seed))
        tree = DecisionTreeClassifier(max_depth=max_depth, max_features=max_features,
                                      random_state=int(tree_seed)).fit(X[boot], y[boot])
        votes[b] = tree.predict(X_query)
        if len(oob):
            np.add.at(oob_counts, (oob, np.searchsorted(classes, tree.predict(X[oob]))), 1)
    covered = oob_counts.sum(1) > 0
    oob_pred = np.where(covered, classes[np.argmax(oob_counts, axis=1)], -1)
    return {"predictions": majority_vote(votes, classes), "oob_predictions": oob_pred,
            "oob_counts": oob_counts.sum(1), "oob_coverage": float(covered.mean()),
            "oob_accuracy": float(np.mean(oob_pred[covered] == y[covered])) if covered.any() else float("nan")}
