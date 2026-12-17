"""From-scratch classifiers vs scikit-learn on bundled and synthetic data."""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix as sk_cm, f1_score, log_loss, precision_score, recall_score
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dsalgo.classification import knn, linear, metrics, naive_bayes as nb, trees


def split(X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    Xtr, Xte, _, _ = metrics.standardize_train_apply(Xtr, Xte)
    return Xtr, Xte, ytr, yte


@pytest.fixture(scope="module")
def sets():
    return {"cancer": split(*load_breast_cancer(return_X_y=True)),
            "wine": split(*load_wine(return_X_y=True)),
            "digits": split(*load_digits(return_X_y=True)),
            "moons": split(*make_moons(600, noise=0.25, random_state=0))}


def test_metrics_match_sklearn(sets):
    _, _, _, y = sets["cancer"]
    pred = np.random.default_rng(0).integers(0, 2, len(y))
    m = metrics.binary_metrics(y, pred)
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred)) and m["f1"] == pytest.approx(f1_score(y, pred))
    assert metrics.binary_metrics(np.zeros(5), np.zeros(5))["f1"] == 0.0
    yt, yp = sets["wine"][3], np.roll(sets["wine"][3], 3)
    assert np.array_equal(metrics.confusion_matrix(yt, yp, [0, 1, 2]), sk_cm(yt, yp))


def test_standardization_uses_training_rows_only(sets):
    X = load_wine().data
    A, B, mu, sd = metrics.standardize_train_apply(X[:100], X[100:])
    ref = StandardScaler().fit(X[:100])
    assert np.allclose(A, ref.transform(X[:100])) and np.allclose(B, ref.transform(X[100:]))


@pytest.mark.parametrize("name", ["cancer", "wine", "digits", "moons"])
@pytest.mark.parametrize("k", [1, 5, 15])
def test_knn_matches_sklearn(sets, name, k):
    Xtr, Xte, ytr, yte = sets[name]
    pred, post = knn.knn_predict(Xtr, ytr, Xte, k)
    ref = KNeighborsClassifier(k, algorithm="brute").fit(Xtr, ytr)
    assert np.allclose(post, ref.predict_proba(Xte))
    assert np.mean(pred == ref.predict(Xte)) >= 0.99     # sklearn breaks exact vote ties differently
    assert np.allclose(knn.knn_posterior(Xte[0], Xtr, ytr, k, np.unique(ytr)), post[0])


# digits is excluded: some pixels are constant within a class, where the 1e-9 variance
# floor and sklearn's relative var_smoothing legitimately give different posteriors.
@pytest.mark.parametrize("name", ["cancer", "wine", "moons"])
def test_gaussian_nb_matches_sklearn(sets, name):
    Xtr, Xte, ytr, yte = sets[name]
    pred, post, classes = nb.naive_bayes_predict(Xtr, ytr, Xte, "gaussian")
    # sklearn adds var_smoothing * max(var) to every variance; match that and our floor.
    ref = GaussianNB(var_smoothing=1e-12).fit(Xtr, ytr)
    agree = np.mean(pred == ref.predict(Xte))
    assert agree >= 0.99
    ok = np.isfinite(ref.predict_log_proba(Xte)).all(1)
    assert np.allclose(post[ok], ref.predict_proba(Xte)[ok], atol=1e-6)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 5.0])
def test_bernoulli_nb_matches_sklearn(alpha):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    X = rng.binomial(1, np.where(y[:, None] == 1, np.linspace(.2, .8, 12), np.linspace(.6, .1, 12)))
    pred, post, _ = nb.naive_bayes_predict(X[:400], y[:400], X[400:], "bernoulli", alpha)
    ref = BernoulliNB(alpha=alpha).fit(X[:400], y[:400])
    assert np.allclose(post, ref.predict_proba(X[400:]), atol=1e-12)
    assert np.array_equal(pred, ref.predict(X[400:]))
    assert np.allclose(nb.bernoulli_parameters(X[:400], y[:400], alpha)["prob"], np.exp(ref.feature_log_prob_))


def _gaussian_binary():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 300)
    X = rng.normal(size=(600, 3)) + (2 * y - 1)[:, None] * np.array([0.8, 0.4, 0.0])
    return split(X, y)


@pytest.mark.parametrize("name", ["moons", "gaussian"])
def test_logistic_gd_converges_to_sklearn_optimum(sets, name):
    # Well-conditioned problems: on near-separable data plain GD is correct but slow.
    Xtr, Xte, ytr, yte = sets[name] if name in sets else _gaussian_binary()
    A = np.c_[np.ones(len(Xtr)), Xtr]
    w, hist = linear.logistic_gradient_descent(A, ytr, learning_rate=1.0, max_steps=20_000, tol=1e-8)
    ref = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(Xtr, ytr)   # C=inf means no penalty
    assert np.allclose(w, np.r_[ref.intercept_, ref.coef_[0]], atol=1e-4)
    assert np.all(np.diff(hist) <= 1e-12)                                  # loss never increases
    p = linear.stable_sigmoid(np.c_[np.ones(len(Xte)), Xte] @ w)
    assert linear.binary_cross_entropy(yte, p) == pytest.approx(log_loss(yte, ref.predict_proba(Xte)[:, 1]), abs=1e-4)


def test_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(50), rng.normal(size=(50, 3))]
    y, w, l2, h = rng.integers(0, 2, 50), rng.normal(size=4), 0.3, 1e-6

    def f(v):
        return linear._mean_logistic_loss(X, y, v) + l2 / 2 * np.sum(v[1:] ** 2)

    num_g = np.array([(f(w + h * e) - f(w - h * e)) / (2 * h) for e in np.eye(4)])
    assert np.allclose(linear.logistic_gradient(X, y, w, l2), num_g, atol=1e-7)
    num_H = np.array([(linear.logistic_gradient(X, y, w + h * e, l2) - linear.logistic_gradient(X, y, w - h * e, l2)) / (2 * h)
                      for e in np.eye(4)])
    assert np.allclose(linear.logistic_hessian(X, w, l2), num_H, atol=1e-6)


def test_sigmoid_softmax_svm_kernel():
    z = np.array([-1000., -2.25, 0., 2.25, 1000.])
    assert np.all(np.isfinite(linear.stable_sigmoid(z))) and linear.stable_sigmoid(z)[2] == 0.5
    rng = np.random.default_rng(2)
    X, W, t = rng.normal(size=(8, 4)), rng.normal(size=(4, 3)), rng.integers(0, 3, 8)
    loss, P = linear.softmax_loss_probabilities(X, W, t)
    assert loss == pytest.approx(log_loss(t, P, labels=[0, 1, 2])) and np.allclose(P.sum(1), 1)
    assert np.allclose(linear.softmax_loss_probabilities(X, W + 5.0, t)[1], P)     # shift invariance
    A, B = rng.normal(size=(30, 5)), rng.normal(size=(10, 5))
    assert np.allclose(linear.rbf_kernel(A, B, 0.8), sk_rbf(A, B, gamma=0.8))
    hinge, obj = linear.svm_primal_objective(A, np.sign(A[:, 0]), np.ones(5) * .3, .1, 2.0)
    assert obj == pytest.approx(0.5 * 5 * .09 + 2.0 * hinge)


def test_impurities_and_root_split_match_sklearn(sets):
    assert trees.node_impurities([5, 5]) == (0.5, 1.0) and trees.node_impurities([0, 0]) == (0.0, 0.0)
    Xtr, _, ytr, _ = sets["wine"]
    j, t, gain = trees.best_gini_split(Xtr, ytr)
    stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr, ytr)
    assert j == stump.tree_.feature[0] and t == pytest.approx(stump.tree_.threshold[0])


@pytest.mark.parametrize("name", ["cancer", "wine", "moons", "digits"])
@pytest.mark.parametrize("depth", [2, 4, 8])
def test_tree_training_fit_matches_sklearn(sets, name, depth):
    # sklearn permutes features at each node, so equal-gain splits are broken in a
    # random order (its own trees disagree across random_state). Compare what is
    # tie-independent: training accuracy of the greedy tree.
    Xtr, _, ytr, _ = sets[name]
    _, fit = trees.decision_tree(Xtr, ytr, Xtr, max_depth=depth)
    ref = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
    assert np.mean(fit == ytr) == pytest.approx(ref.score(Xtr, ytr), abs=0.01)


@pytest.mark.parametrize("depth", [2, 4, 8])
def test_tree_predictions_match_sklearn_without_ties(sets, depth):
    # On 2-D continuous data ties are rare; at least one of sklearn's feature
    # orderings must reproduce our predictions exactly.
    Xtr, Xte, ytr, _ = sets["moons"]
    _, pred = trees.decision_tree(Xtr, ytr, Xte, max_depth=depth)
    agree = [np.mean(pred == DecisionTreeClassifier(max_depth=depth, random_state=r).fit(Xtr, ytr).predict(Xte))
             for r in range(10)]
    assert max(agree) == 1.0


def test_bootstrap_and_votes():
    boot, oob = trees.bootstrap_oob(5000, 3)
    assert set(oob).isdisjoint(boot) and len(oob) / 5000 == pytest.approx(np.exp(-1), abs=0.02)
    assert np.array_equal(trees.majority_vote(np.array([[2, 5], [5, 5], [2, 2], [5, 2]]), [2, 5]), [2, 2])


def test_forest_oob_tracks_test_accuracy(sets):
    Xtr, Xte, ytr, yte = sets["cancer"]
    out = trees.random_forest_oob(Xtr, ytr, Xte, n_estimators=60, seed=0)
    assert out["oob_coverage"] == 1.0
    assert abs(out["oob_accuracy"] - np.mean(out["predictions"] == yte)) < 0.05
