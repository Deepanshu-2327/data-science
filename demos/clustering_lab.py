"""Clustering lab: geometry, real data, high dimensions and scalability.

Runs the five from-scratch algorithms and writes results/clustering.json plus
figures/clustering_*.png.  python demos/clustering_lab.py
"""
import json
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from _style import FIG, NOISE, RES, SERIES, plt, save
from dsalgo.clustering import birch, density, hierarchical, kmeans, pca, validation
from dsalgo.datasets.clustering import geometry_suite, high_dimensional, real_suite, scale_blobs

# A few sensible settings per dataset, chosen by inspection (not a grid search).
DBSCAN = {"blobs": (.5, 5), "anisotropic": (.45, 5), "unequal density": (.45, 4), "moons": (.2, 5),
          "circles": (.25, 4), "noise": (.5, 5), "iris": (.8, 5), "wine": (2.3, 5), "penguins": (.6, 5),
          "digits 0-4": (6.0, 5)}
BIRCH_T = {"blobs": .6, "anisotropic": .6, "unequal density": .6, "moons": .25, "circles": .25, "noise": .6,
           "iris": .6, "wine": 1.6, "penguins": .6, "digits 0-4": 4.0}
ALGOS = ["K-means", "Mini-batch K-means", "Agglomerative (average)", "DBSCAN", "BIRCH"]


def run_all(name, X, K):
    eps, m = DBSCAN[name]
    return {
        "K-means": kmeans.kmeans(X, K, seed=0)[0],
        "Mini-batch K-means": kmeans.minibatch_kmeans(X, K, batch_size=min(40, len(X)), seed=1)[0],
        "Agglomerative (average)": hierarchical.agglomerative(X, K, "average")[0],
        "DBSCAN": density.dbscan(X, eps, m),
        "BIRCH": birch.birch(X, K, BIRCH_T[name], seed=2)[0],
    }


def scores(X, y, labels):
    M = validation.contingency(labels, y)
    return {"silhouette": round(validation.silhouette(X, labels), 3), "nmi": round(validation.nmi(M), 3),
            "rand": round(validation.rand_index(y, labels), 3), "clusters": int(len(set(labels) - {-1})),
            "noise": int(np.sum(labels == -1))}


def align(labels, y):
    """Recolour predicted clusters to their best-matching true class so colours follow the entity."""
    p, t = np.unique(labels[labels >= 0]), np.unique(y[y >= 0])
    if len(p) == 0:
        return labels
    M = np.array([[np.sum((labels == a) & (y == b)) for b in t] for a in p])
    r, c = linear_sum_assignment(-M)
    mapping = {p[i]: t[j] for i, j in zip(r, c)}
    spare = iter(range(len(t), len(t) + len(p)))
    for v in p:                       # clusters with no matching class get the next free slot
        mapping.setdefault(v, next(spare))
    return np.array([-1 if v < 0 else mapping[v] for v in labels])


def geometry_figure(results, data):
    names = list(data)
    fig, axes = plt.subplots(len(names), len(ALGOS), figsize=(13, 2.35 * len(names)))
    for r, name in enumerate(names):
        X, y, _ = data[name]
        for c, algo in enumerate(ALGOS):
            ax = axes[r, c]
            lab = align(results[name]["labels"][algo], y)
            colours = [NOISE if v < 0 else SERIES[v % len(SERIES)] for v in lab]
            ax.scatter(X[:, 0], X[:, 1], s=9, c=colours, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#e6e6e6")
            nmi = results[name]["scores"][algo]["nmi"]
            ax.text(.03, .04, f"NMI {nmi:.2f}", transform=ax.transAxes, fontsize=8, color="#6b6b6b")
            if r == 0:
                ax.set_title(algo, fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=9, color="#1f1f1f")
    fig.suptitle("Same coordinates, five algorithms (grey = DBSCAN noise)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "clustering_geometry.png")


def main():
    out = {"geometry": {}, "real": {}, "high_dimensional": {}, "scalability": []}
    data = geometry_suite()
    geo = {}
    for name, (X, y, K) in data.items():
        labels = run_all(name, X, K)
        geo[name] = {"labels": labels, "scores": {a: scores(X, y, l) for a, l in labels.items()}}
        out["geometry"][name] = geo[name]["scores"]
    geometry_figure(geo, data)

    for name, (X, y, K) in real_suite().items():
        labels = run_all(name, X, K)
        out["real"][name] = {a: scores(X, y, l) for a, l in labels.items()}

    # High dimensions: distance concentration and the effect of PCA on K-means.
    X, y = high_dimensional()
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.nan)
    hd = {"nearest_over_farthest": round(float(np.nanmean(np.nanmin(D, 1) / np.nanmax(D, 1))), 3)}
    for k in (None, 2, 5, 10, 20):
        Z = X if k is None else pca.pca(X, k)
        lab = kmeans.kmeans(Z, 3, seed=0)[0]
        hd["full (50-D)" if k is None else f"PCA {k}"] = scores(Z, y, lab)
    hd["variance_top5"] = round(float(pca.explained_variance_ratio(X)[:5].sum()), 3)
    out["high_dimensional"] = hd

    # Scalability: wall-clock of full vs mini-batch K-means vs BIRCH compression.
    for n in (500, 2000, 6000):
        Xs, ys = scale_blobs(n)
        row = {"n": n}
        t = time.perf_counter(); lab, C, h = kmeans.kmeans(Xs, 5, seed=0); row["kmeans_s"] = time.perf_counter() - t
        row["kmeans_distortion"] = h[-1]
        t = time.perf_counter(); lab, C, h, _ = kmeans.minibatch_kmeans(Xs, 5, 100, max_iters=100, seed=0)
        row["minibatch_s"] = time.perf_counter() - t; row["minibatch_distortion"] = h[-1]
        t = time.perf_counter(); bl, cnt, _, _ = birch.birch(Xs, 5, threshold=1.0)
        row["birch_s"] = time.perf_counter() - t; row["birch_leaves"] = int(len(cnt))
        row["birch_nmi"] = validation.nmi(validation.contingency(bl, ys))
        out["scalability"].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ns = [r["n"] for r in out["scalability"]]
    for key, lab, col in [("kmeans_s", "K-means (full batch)", SERIES[0]), ("minibatch_s", "Mini-batch K-means", SERIES[1]),
                          ("birch_s", "BIRCH (one pass)", SERIES[2])]:
        v = [r[key] for r in out["scalability"]]
        ax.plot(ns, v, marker="o", ms=5, color=col)
        ax.annotate(lab, (ns[-1], v[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color="#1f1f1f")
    ax.set_xlabel("points"); ax.set_ylabel("seconds"); ax.set_xticks(ns)
    ax.set_title("Runtime as N grows (NumPy, single core)", loc="left")
    ax.set_xlim(right=ns[-1] * 1.45)
    save(fig, "clustering_scalability.png")

    json.dump(out, open(RES / "clustering.json", "w"), indent=2)
    print(json.dumps({"real": out["real"], "high_dimensional": hd, "scalability": out["scalability"]}, indent=1))


if __name__ == "__main__":
    main()
