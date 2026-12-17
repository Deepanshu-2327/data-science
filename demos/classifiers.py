"""From-scratch classifiers vs scikit-learn on held-out test sets.

Hyperparameters are chosen on a validation split, frozen, then scored once on
test. Writes results/classification.json and figures/classification_*.png.
"""
import json
import time

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_circles, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from _style import RES, SERIES, plt, save
from dsalgo.classification import knn, linear, metrics, naive_bayes as nb, trees

K_VALUES = (1, 3, 5, 9, 15, 31)
DEPTHS = (1, 2, 3, 4, 6, 8)


def three_way(X, y, seed=0):
    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=.4, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xr, yr, test_size=.5, stratify=yr, random_state=seed)
    Xtr, Xva, mu, sd = metrics.standardize_train_apply(Xtr, Xva)
    return Xtr, ytr, Xva, yva, (Xte - mu) / sd, yte


def datasets():
    return {"breast cancer": load_breast_cancer(return_X_y=True), "wine": load_wine(return_X_y=True),
            "digits": load_digits(return_X_y=True), "moons": make_moons(1000, noise=.25, random_state=0),
            "circles": make_circles(1000, noise=.1, factor=.4, random_state=0)}


def fit_logistic(Xtr, ytr, Xq):
    w, _ = linear.logistic_gradient_descent(np.c_[np.ones(len(Xtr)), Xtr], ytr, 0.5, 3000, 1e-6)
    return (linear.stable_sigmoid(np.c_[np.ones(len(Xq)), Xq] @ w) >= .5).astype(int)


def main():
    out = {}
    for name, (X, y) in datasets().items():
        Xtr, ytr, Xva, yva, Xte, yte = three_way(X, y)
        row = {}
        k, _ = knn.select_k(Xtr, ytr, Xva, yva, K_VALUES)
        t = time.perf_counter(); pred = knn.knn_predict(Xtr, ytr, Xte, k)[0]
        row["k-NN"] = {"k": k, "acc": np.mean(pred == yte), "sklearn": KNeighborsClassifier(k).fit(Xtr, ytr).score(Xte, yte),
                       "predict_s": time.perf_counter() - t}
        pred = nb.naive_bayes_predict(Xtr, ytr, Xte)[0]
        row["Gaussian NB"] = {"acc": np.mean(pred == yte), "sklearn": GaussianNB().fit(Xtr, ytr).score(Xte, yte)}
        va = [np.mean(trees.decision_tree(Xtr, ytr, Xva, d)[1] == yva) for d in DEPTHS]
        d = DEPTHS[int(np.argmax(va))]
        pred = trees.decision_tree(Xtr, ytr, Xte, d)[1]
        row["decision tree"] = {"depth": d, "acc": np.mean(pred == yte),
                                "sklearn": DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr).score(Xte, yte)}
        f = trees.random_forest_oob(Xtr, ytr, Xte, n_estimators=100, seed=0)
        row["random forest"] = {"acc": np.mean(f["predictions"] == yte), "oob_acc": f["oob_accuracy"],
                                "sklearn": RandomForestClassifier(100, random_state=0).fit(Xtr, ytr).score(Xte, yte)}
        if len(np.unique(y)) == 2:
            from sklearn.linear_model import LogisticRegression
            pred = fit_logistic(Xtr, ytr, Xte)
            row["logistic (GD)"] = {"acc": np.mean(pred == yte),
                                    "sklearn": LogisticRegression(penalty=None, max_iter=5000).fit(Xtr, ytr).score(Xte, yte),
                                    "f1": metrics.binary_metrics(yte, pred)["f1"]}
        out[name] = {m: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                     for m, r in row.items()}
        print(name, {m: (r["acc"], r["sklearn"]) for m, r in out[name].items()})

    # Decision regions on moons: one panel per model, same grid and split.
    X, y = make_moons(1000, noise=.25, random_state=0)
    Xtr, ytr, Xva, yva, Xte, yte = three_way(X, y)
    xx, yy = np.meshgrid(np.linspace(-2.5, 2.5, 220), np.linspace(-2.6, 2.6, 220))
    G = np.c_[xx.ravel(), yy.ravel()]
    k = out["moons"]["k-NN"]["k"]; d = out["moons"]["decision tree"]["depth"]
    models = {f"k-NN (k={k})": knn.knn_predict(Xtr, ytr, G, k)[0],
              "Gaussian NB": nb.naive_bayes_predict(Xtr, ytr, G)[0],
              "Logistic regression (GD)": fit_logistic(Xtr, ytr, G),
              f"Decision tree (depth {d})": trees.decision_tree(Xtr, ytr, G, d)[1]}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    from matplotlib.colors import ListedColormap
    for ax, (title, Z) in zip(axes, models.items()):
        ax.contourf(xx, yy, Z.reshape(xx.shape), levels=[-.5, .5, 1.5], cmap=ListedColormap(["#cce3fd", "#fde1d2"]))
        ax.scatter(*Xte.T, c=[SERIES[v] for v in yte], s=8, linewidths=0)
        key = {"k-NN": "k-NN", "Gaussian": "Gaussian NB", "Logistic": "logistic (GD)", "Decision": "decision tree"}[title.split()[0]]
        ax.set_title(f"{title}\ntest accuracy {out['moons'][key]['acc']:.3f}", loc="left", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Moons: learned decision regions (points = held-out test set)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "classification_moons.png")
    json.dump(out, open(RES / "classification.json", "w"), indent=2)


if __name__ == "__main__":
    main()
