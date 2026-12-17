"""Least squares and ridge vs scikit-learn."""
import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from dsalgo.regression import least_squares as ls


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 300)
    return x, 1 + 2 * x - 3 * x ** 2 + 0.25 * rng.normal(size=300)


def test_design_matrix(xy):
    x, _ = xy
    assert np.allclose(ls.design_matrix(x, 5), PolynomialFeatures(5).fit_transform(x[:, None]))
    assert np.allclose(ls.design_matrix(np.array([-1., 0, 2]), 2), [[1, -1, 1], [1, 0, 0], [1, 2, 4]])


@pytest.mark.parametrize("degree", [1, 3, 7])
def test_ols_matches_sklearn(xy, degree):
    x, y = xy
    P = ls.design_matrix(x, degree)
    ref = LinearRegression().fit(P[:, 1:], y)
    assert np.allclose(ls.ols(P, y), np.r_[ref.intercept_, ref.coef_], atol=1e-8)
    _, _, viol = ls.projection_diagnostics(P, y)
    assert viol < 1e-9


def test_ols_on_real_multivariate_data():
    X, y = load_diabetes(return_X_y=True)
    P = np.c_[np.ones(len(X)), X]
    ref = LinearRegression().fit(X, y)
    assert np.allclose(ls.ols(P, y), np.r_[ref.intercept_, ref.coef_], atol=1e-6)


@pytest.mark.parametrize("lam", [0.0, 0.01, 1.0, 50.0])
def test_ridge_leaves_intercept_unpenalised(xy, lam):
    # sklearn's Ridge centres the data, which is exactly an unpenalised intercept.
    x, y = xy
    P = ls.design_matrix(x, 6)
    ref = Ridge(alpha=lam, solver="cholesky", tol=1e-12).fit(P[:, 1:], y)
    assert np.allclose(ls.ridge(P, y, lam), np.r_[ref.intercept_, ref.coef_], atol=1e-7)


def test_ridge_shrinks_coefficients(xy):
    x, y = xy
    P = ls.design_matrix(x, 9)
    norms = [np.linalg.norm(ls.ridge(P, y, lam)[1:]) for lam in (0.0, 0.1, 1.0, 10.0)]
    assert all(a > b for a, b in zip(norms, norms[1:]))


def test_standardize_and_split():
    X = np.c_[np.ones(50), np.random.default_rng(0).normal(3, 2, (50, 3))]
    Z = ls.standardize(X)
    assert np.allclose(Z[:, 0], 1) and np.allclose(Z[:, 1:], StandardScaler().fit_transform(X[:, 1:]), atol=1e-7)
    tr, va, te = ls.split_indices(101, 0.6, 0.2, 7)
    assert (len(tr), len(va), len(te)) == (60, 20, 21) and sorted(np.r_[tr, va, te]) == list(range(101))


def test_model_selection(xy):
    x, y = xy
    deg, errs = ls.select_degree(x[:200], y[:200], x[200:], y[200:], (1, 2, 3, 5, 9))
    assert deg == 2 and errs[0] > 3 * errs[1]
    lam, errs = ls.select_ridge(x[:40], y[:40], x[200:], y[200:], 9, (0.0, 0.001, 0.01, 0.1, 1.0))
    assert isinstance(lam, float) and lam > 0 and errs[0] > errs.min()     # regularisation helps a small sample
    tr, va = ls.learning_curve(x[:200], y[:200], x[200:], y[200:], 3, (20, 50, 100, 200), 1)
    assert tr[0] < va[0] and va[-1] < va[0]
