"""Polynomial degree selection, ridge regularisation and learning curves.

Writes results/regression.json and figures/regression.png.
"""
import json

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

from _style import RES, SERIES, plt, save
from dsalgo.regression import least_squares as ls


def make(kind, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    f = {"quadratic": lambda x: 1 + 2 * x - 3 * x ** 2, "oscillatory": lambda x: np.sin(3 * np.pi * x),
         "linear": lambda x: .5 + 1.2 * x}[kind]
    return x, f(x) + (0.25 if kind != "linear" else 0.2) * rng.normal(size=n), f


def split(x, y, seed=0):
    tr, va, te = ls.split_indices(len(x), .6, .2, seed)
    return x[tr], y[tr], x[va], y[va], x[te], y[te]


def main():
    out = {}
    degrees = (1, 2, 3, 5, 7, 9, 12)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for kind, col in [("quadratic", SERIES[0]), ("oscillatory", SERIES[1])]:
        x, y, f = make(kind, 500, 1)
        xtr, ytr, xva, yva, xte, yte = split(x, y)
        best, errs = ls.select_degree(xtr, ytr, xva, yva, degrees)
        train = [ls.mse(ytr, ls.design_matrix(xtr, d) @ ls.ols(ls.design_matrix(xtr, d), ytr)) for d in degrees]
        w = ls.ols(ls.design_matrix(xtr, best), ytr)
        out[kind] = {"best_degree": best, "validation_mse": dict(zip(map(str, degrees), np.round(errs, 4))),
                     "test_mse": round(ls.mse(yte, ls.design_matrix(xte, best) @ w), 4)}
        axes[0].plot(degrees, errs, color=col, marker="o", ms=5, label=f"{kind}: validation (best degree {best})")
        axes[0].plot(degrees, train, color=col, ls=":", lw=1.5, label=f"{kind}: train")
    axes[0].set_yscale("log"); axes[0].set_xlabel("polynomial degree"); axes[0].set_ylabel("MSE")
    axes[0].set_title("Choosing the polynomial degree", loc="left")
    axes[0].set_xticks(degrees); axes[0].legend(loc="upper right")

    # Ridge on a small sample with a degree-9 polynomial.
    x, y, f = make("quadratic", 60, 2)
    xs, ys, _ = make("quadratic", 400, 3)
    lambdas = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    lam, errs = ls.select_ridge(x[:40], y[:40], x[40:], y[40:], 9, lambdas)
    grid = np.linspace(-1, 1, 200)
    P = ls.design_matrix(x[:40], 9)
    for l, col, label in [(0.0, SERIES[1], "OLS, degree 9"), (lam, SERIES[0], f"ridge, lambda={lam:g}")]:
        w = ls.ridge(P, y[:40], l)
        axes[1].plot(grid, ls.design_matrix(grid, 9) @ w, color=col, label=label)
    axes[1].scatter(x[:40], y[:40], s=12, color="#6b6b6b", linewidths=0, label="training points")
    axes[1].plot(grid, f(grid), color="#1f1f1f", lw=1, ls="--", label="true curve")
    axes[1].set_ylim(-6, 3); axes[1].legend(loc="lower center")
    axes[1].set_title("40 points: ridge tames a degree-9 fit", loc="left")
    test_ols = ls.mse(ys, ls.design_matrix(xs, 9) @ ls.ridge(P, y[:40], 0.0))
    test_ridge = ls.mse(ys, ls.design_matrix(xs, 9) @ ls.ridge(P, y[:40], lam))
    out["ridge_small_sample"] = {"selected_lambda": lam, "validation_mse": dict(zip(map(str, lambdas), np.round(errs, 4))),
                                 "fresh_data_mse_ols": round(test_ols, 4), "fresh_data_mse_ridge": round(test_ridge, 4),
                                 "coef_norm_ols": round(float(np.linalg.norm(ls.ridge(P, y[:40], 0)[1:])), 2),
                                 "coef_norm_ridge": round(float(np.linalg.norm(ls.ridge(P, y[:40], lam)[1:])), 2)}

    x, y, _ = make("quadratic", 800, 4)
    xtr, ytr, xva, yva, _, _ = split(x, y)
    sizes = (15, 30, 60, 120, 240, 480)
    out["learning_curves"] = {}
    for deg, col in [(1, SERIES[1]), (3, SERIES[0]), (9, SERIES[2])]:
        tr, va = ls.learning_curve(xtr, ytr, xva, yva, deg, sizes, 0)
        axes[2].plot(sizes, va, color=col, marker="o", ms=4, label=f"degree {deg}: validation")
        axes[2].plot(sizes, tr, color=col, ls=":", lw=1.5, label=f"degree {deg}: train")
        out["learning_curves"][str(deg)] = {"train": np.round(tr, 4).tolist(), "validation": np.round(va, 4).tolist()}
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_xticks(sizes); axes[2].set_xticklabels(map(str, sizes)); axes[2].minorticks_off()
    axes[2].set_xlabel("training points"); axes[2].set_ylabel("MSE"); axes[2].set_title("Learning curves", loc="left")
    axes[2].legend(loc="lower right", ncol=1, fontsize=7)
    fig.tight_layout()
    save(fig, "regression.png")

    X, y = load_diabetes(return_X_y=True)
    w = ls.ols(np.c_[np.ones(len(X)), X], y)
    ref = LinearRegression().fit(X, y)
    out["diabetes_ols_max_abs_diff_vs_sklearn"] = float(np.max(np.abs(w - np.r_[ref.intercept_, ref.coef_])))
    json.dump(out, open(RES / "regression.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
