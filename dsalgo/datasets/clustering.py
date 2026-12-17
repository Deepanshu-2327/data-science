"""Synthetic geometries and bundled real datasets for the clustering lab."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits, load_iris, load_wine, make_circles, make_moons


def _std(X):
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd == 0, 1, sd)


def geometry_suite(seed: int = 3) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Six 2-D shapes that each stress a different clustering assumption -> (X, y, K)."""
    rng = np.random.default_rng(seed)
    out = {}
    out["blobs"] = (np.vstack([rng.normal(c, .45, (60, 2)) for c in ([-3, -1], [0, 3], [3, -1])]),
                    np.repeat([0, 1, 2], 60), 3)
    covs = [[[1.3, .9], [.9, .9]], [[1.1, -.75], [-.75, .85]], [[.7, .15], [.15, .28]]]
    out["anisotropic"] = (np.vstack([rng.multivariate_normal(m, c, 60) for m, c in zip(([-2.8, 1], [2.6, 1.3], [0, -2.8]), covs)]),
                          np.repeat([0, 1, 2], 60), 3)
    out["unequal density"] = (np.vstack([rng.normal([-3, 0], .22, (45, 2)), rng.normal([0, 2.4], .65, (60, 2)),
                                         rng.normal([3, -.5], 1.05, (60, 2))]), np.repeat([0, 1, 2], [45, 60, 60]), 3)
    X, y = make_moons(200, noise=.06, random_state=seed)
    out["moons"] = (X, y, 2)
    X, y = make_circles(200, noise=.04, factor=.4, random_state=seed)
    out["circles"] = (X, y, 2)
    core = np.vstack([rng.normal(c, .35, (50, 2)) for c in ([-2.5, 0], [2.5, 0], [0, 3])])
    out["noise"] = (np.vstack([core, rng.uniform([-5, -3.5], [5, 5], (25, 2))]),
                    np.r_[np.repeat([0, 1, 2], 50), np.full(25, -1)], 3)
    return out


def real_suite() -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Standardised real datasets -> (X, y, K). Penguins needs the optional palmerpenguins package."""
    out = {"iris": (_std(load_iris().data), load_iris().target, 3),
           "wine": (_std(load_wine().data), load_wine().target, 3)}
    try:
        from palmerpenguins import load_penguins
        p = load_penguins().dropna(subset=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"])
        X = p[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]].to_numpy(float)
        out["penguins"] = (_std(X), p.species.map({"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}).to_numpy(), 3)
    except ImportError:
        pass
    d = load_digits()
    keep = d.target < 5
    out["digits 0-4"] = (_std(d.data[keep]), d.target[keep], 5)
    return out


def high_dimensional(seed: int = 4, n_per: int = 70, informative: int = 5, nuisance: int = 45):
    """3 clusters separated in 5 coordinates, buried under 45 noisy ones -> (X, y)."""
    rng = np.random.default_rng(seed)
    centres = np.array([[-3, -2, 0, 1, 2], [0, 2.5, -2, 0, 1], [3, -1, 2.5, -2, 0]], float)[:, :informative]
    info = np.vstack([rng.normal(c, .65, (n_per, informative)) for c in centres])
    X = np.hstack([info, rng.normal(0, 2.2, (len(info), nuisance))])
    return _std(X), np.repeat([0, 1, 2], n_per)


def scale_blobs(n: int, seed: int = 5):
    rng = np.random.default_rng(seed)
    centres = np.array([[-6, -2], [-3, 4], [0, 0], [3.5, 4], [6, -2]], float)
    y = rng.integers(0, 5, n)
    return centres[y] + rng.normal(0, .75, (n, 2)), y
