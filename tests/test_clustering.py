"""From-scratch clustering vs scikit-learn / SciPy reference implementations."""
import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_iris, load_wine, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, rand_score, silhouette_score

from dsalgo.clustering import birch, density, hierarchical, kmeans, pca, validation

TOL = 1e-10


def _std(X):
    return (X - X.mean(0)) / X.std(0)


@pytest.fixture(scope="module")
def data():
    return {
        "blobs": make_blobs(300, centers=4, cluster_std=1.0, random_state=0),
        "moons": make_moons(200, noise=0.06, random_state=0),
        "iris": (_std(load_iris().data), load_iris().target),
        "wine": (_std(load_wine().data), load_wine().target),
    }


# ----------------------------------------------------------------- K-means
@pytest.mark.parametrize("name", ["blobs", "iris", "wine"])
def test_lloyd_matches_sklearn_from_same_start(data, name):
    X, _ = data[name]
    C0 = kmeans.kmeans_plus_plus(X, 3, seed=1)
    labels, C, hist = kmeans.kmeans(X, 3, init_centroids=C0, max_iters=300)
    ref = KMeans(3, init=C0, n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(X)
    assert np.array_equal(labels, ref.labels_)
    assert np.allclose(C, ref.cluster_centers_, atol=1e-8)
    assert hist[-1] == pytest.approx(ref.inertia_, rel=1e-9)
    assert all(a >= b - 1e-9 for a, b in zip(hist, hist[1:]))          # distortion never increases


def test_kmeanspp_handles_duplicate_points():
    X = np.zeros((5, 2))
    assert kmeans.kmeans_plus_plus(X, 3).shape == (3, 2)


def test_minibatch_reaches_near_lloyd_distortion(data):
    X, _ = data["blobs"]
    _, _, full, _ = (*kmeans.kmeans(X, 4, seed=0), None)
    _, _, mb, counts = kmeans.minibatch_kmeans(X, 4, batch_size=50, max_iters=200, seed=0)
    assert mb[-1] <= 1.05 * full[-1] and counts.sum() == 200 * 50


# ---------------------------------------------------------- hierarchical
@pytest.mark.parametrize("method", ["single", "complete", "average"])
@pytest.mark.parametrize("name", ["iris", "moons"])
def test_agglomerative_matches_scipy(data, name, method):
    X = data[name][0][:120]
    labels, hist = hierarchical.agglomerative(X, 1, linkage=method)
    Z = linkage(X, method=method)
    assert np.allclose(sorted(h[2] for h in hist), np.sort(Z[:, 2]), atol=TOL)   # every merge height
    for k in (2, 3, 5):
        mine, _ = hierarchical.agglomerative(X, k, linkage=method)
        assert adjusted_rand_score(mine, fcluster(Z, k, "maxclust")) == pytest.approx(1.0)


def test_lance_williams_equals_recomputed_linkage(data):
    X, _ = data["blobs"]
    lab = np.repeat([0, 1, 2], 100)
    for name, fn in [("single", hierarchical.single_linkage), ("complete", hierarchical.complete_linkage),
                     ("average", hierarchical.average_linkage)]:
        merged = np.where(lab == 1, 0, lab)
        lw = hierarchical.lance_williams(fn(X, lab, 0, 2), fn(X, lab, 1, 2), fn(X, lab, 0, 1), 100, 100, 100, name)
        assert lw == pytest.approx(fn(X, merged, 0, 2), rel=1e-12)


def test_dendrogram_cut():
    h = np.array([.18, .31, .46, .72, 1.05, 1.42, 3.85])
    assert hierarchical.clusters_at_cut(h, 2.0) == 2 and hierarchical.clusters_at_cut(h, 0.31) == 6
    assert hierarchical.clusters_at_cut(np.array([]), 1.0) == 1


# ------------------------------------------------------------------ DBSCAN
@pytest.mark.parametrize("name,eps,m", [("moons", 0.15, 5), ("blobs", 0.6, 6), ("iris", 0.6, 4)])
def test_dbscan_matches_sklearn(data, name, eps, m):
    X, _ = data[name]
    ref = DBSCAN(eps=eps, min_samples=m).fit(X)
    mine = density.dbscan(X, eps, m)
    types = density.point_types(X, eps, m)
    core = np.zeros(len(X), bool); core[ref.core_sample_indices_] = True
    assert np.array_equal(types == 2, core)
    assert np.array_equal(mine == -1, ref.labels_ == -1)
    assert np.array_equal(mine, ref.labels_)          # same scan order -> identical labels


# --------------------------------------------------------------------- PCA
@pytest.mark.parametrize("name", ["iris", "wine"])
def test_pca_matches_sklearn_up_to_sign(data, name):
    X, _ = data[name]
    Z, R = pca.pca(X, 3), PCA(3).fit_transform(X)
    signs = np.sign(np.sum(Z * R, axis=0))
    assert np.allclose(Z * signs, R, atol=1e-10)


def test_pca_rejects_bad_k():
    with pytest.raises(ValueError):
        pca.pca(np.ones((4, 2)), 3)


# -------------------------------------------------------------- validation
@pytest.mark.parametrize("name", ["blobs", "iris", "wine"])
def test_scores_match_sklearn(data, name):
    X, y = data[name]
    pred, _, _ = kmeans.kmeans(X, 3, seed=0)
    assert validation.silhouette(X, pred) == pytest.approx(silhouette_score(X, pred), abs=TOL)
    M = validation.contingency(pred, y)
    assert validation.nmi(M) == pytest.approx(normalized_mutual_info_score(y, pred, average_method="geometric"), abs=TOL)
    assert validation.rand_index(y, pred) == pytest.approx(rand_score(y, pred), abs=TOL)


def test_purity_orientation():
    M = np.array([[4, 1, 0], [0, 3, 1], [1, 0, 5], [2, 0, 0]])
    assert validation.purity(M) == pytest.approx(14 / 17)
    assert validation.purity(np.zeros((2, 2))) == 0.0


# ------------------------------------------------------------------- BIRCH
def test_cf_additivity(data):
    X, _ = data["blobs"]
    a, b, ab = birch.cf_statistics(X[:120]), birch.cf_statistics(X[120:]), birch.cf_statistics(X)
    assert a[0] + b[0] == ab[0] and np.allclose(a[1] + b[1], ab[1]) and a[2] + b[2] == pytest.approx(ab[2])
    assert birch._radius(ab[0], a[1] + b[1], a[2] + b[2]) == pytest.approx(ab[4])


def test_birch_compresses_and_recovers_separated_blobs():
    X, y = make_blobs(600, centers=[[-6, 0], [0, 6], [6, 0], [0, -6]], cluster_std=0.8, random_state=0)
    labels, counts, cents, radii = birch.birch(X, 4, threshold=1.0)
    assert counts.sum() == len(X) and len(counts) < len(X) / 5 and np.all(radii <= 1.0 + 1e-9)
    assert adjusted_rand_score(y, labels) > 0.95
