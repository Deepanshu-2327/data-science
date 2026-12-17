"""Distances and similarities for numeric, binary and string fields."""
from __future__ import annotations

import numpy as np
from rapidfuzz.distance import JaroWinkler, Levenshtein
from scipy.spatial import distance


def numeric_distances(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(Euclidean, Manhattan)."""
    return float(distance.euclidean(x, y)), float(distance.cityblock(x, y))


def binary_similarities(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(Jaccard, cosine) for 0/1 vectors. Two all-zero vectors are identical (1.0)."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    both = int((x & y).sum())
    either = int((x | y).sum())
    jaccard = 1.0 if either == 0 else both / either
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 and ny == 0:
        cosine = 1.0
    elif nx == 0 or ny == 0:
        cosine = 0.0
    else:
        cosine = both / (nx * ny)
    return float(jaccard), float(cosine)


def levenshtein(a: str, b: str) -> tuple[int, float]:
    """(edit distance, normalised similarity in [0, 1]) on the strings as given."""
    if not a and not b:
        return 0, 1.0
    return int(Levenshtein.distance(a, b)), float(Levenshtein.normalized_similarity(a, b))


def jaro_winkler(a: str, b: str) -> float:
    return float(JaroWinkler.similarity(a, b))


def token_set_jaccard(a: str, b: str) -> float:
    """Word-set overlap after lower-casing; order-insensitive."""
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return 1.0 if not (sa | sb) else len(sa & sb) / len(sa | sb)
