"""Data cleaning: reference checks plus end-to-end scores against the generator's ground truth."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import distance
from scipy.stats import zscore

from dsalgo.cleaning import entity_resolution as er, features, missing_data as md, outliers, profiling, similarity as sim
from dsalgo.datasets.customers import CITY_ALIASES, make_customer_database

WEIGHTS = {"name_sim": .30, "email_sim": .25, "phone_agree": .20, "city_agree": .10, "dob_agree": .15}


@pytest.fixture(scope="module")
def db():
    return make_customer_database()


@pytest.fixture(scope="module")
def resolved(db):
    C, _, _, truth = db
    std = er.standardize_customers(C, CITY_ALIASES)
    pairs = er.candidate_pairs(std)
    dec = er.classify_pairs(er.compare_pairs(std, pairs), WEIGHTS, 0.58, 0.80)
    return std, pairs, dec, truth


def test_similarities_match_scipy():
    x, y = np.array([1, 1, 0, 0, 0, 1, 0, 0]), np.array([1, 0, 1, 0, 0, 1, 0, 0])
    j, c = sim.binary_similarities(x, y)
    assert j == pytest.approx(1 - distance.jaccard(x, y)) and c == pytest.approx(1 - distance.cosine(x, y))
    assert sim.binary_similarities(np.zeros(4, int), np.zeros(4, int)) == (1.0, 1.0)
    assert sim.binary_similarities(np.zeros(4, int), np.ones(4, int))[1] == 0.0
    assert sim.levenshtein("kitten", "sitting")[0] == 3
    assert sim.token_set_jaccard("Rao Ananya", "ananya  rao") == 1.0


def test_profile_matches_pandas(db):
    C, T, K, _ = db
    p = profiling.profile_column(C, "annual_income")
    s = C.annual_income.dropna()
    assert (p["missing"], p["median"], p["q3"]) == (C.annual_income.isna().sum(), s.median(), s.quantile(.75))
    assert np.isnan(profiling.profile_column(C, "city")["mean"])
    top = profiling.top_categories(C, "city", 3)
    assert top["count"].tolist() == C.city.value_counts().head(3).tolist()
    prof = profiling.database_profile(C, T, K, (0, 120), r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    assert len(prof["foreign_key_violations"]["transactions"]) == 15
    assert len(prof["foreign_key_violations"]["contacts"]) == 10


def test_standardisation(db):
    C, *_ = db
    std = er.standardize_customers(C, CITY_ALIASES)
    assert std.city.dropna().isin(set(CITY_ALIASES.values())).all()
    assert std.phone.dropna().str.fullmatch(r"\d{10}").all()
    assert std.phone.isna().sum() == C.phone.isna().sum()          # missing stays missing
    assert C.city.nunique() > std.city.nunique()


def test_blocking_keeps_almost_every_true_pair(resolved):
    std, pairs, _, truth = resolved
    m = er.pair_metrics(pairs, truth["duplicate_pairs"], len(std))
    assert m["recall"] >= 0.99 and m["reduction_ratio"] >= 0.99


def test_matching_precision_and_recall(resolved):
    std, _, dec, truth = resolved
    m = er.pair_metrics(dec.loc[dec.decision == "match", ["i", "j"]].to_numpy(), truth["duplicate_pairs"], len(std))
    assert m["precision"] >= 0.99 and m["recall"] >= 0.95


def test_union_find_matches_scipy_components(resolved):
    std, _, dec, _ = resolved
    labels, golden = er.resolve_entities(std, dec)
    m = dec.loc[dec.decision == "match", ["i", "j"]].to_numpy()
    g = coo_matrix((np.ones(len(m)), (m[:, 0], m[:, 1])), shape=(len(std),) * 2)
    k, ref = connected_components(g, directed=False)
    assert len(golden) == k and pd.crosstab(labels, ref).astype(bool).sum(axis=1).eq(1).all()
    assert labels[0] == 0 and golden.cluster_size.sum() == len(std)


def test_missing_values_unpenalised_in_scoring():
    comp = pd.DataFrame({"i": [0], "j": [1], "name_sim": [1.0], "email_sim": [np.nan], "phone_agree": [1.0],
                         "city_agree": [np.nan], "dob_agree": [np.nan]})
    assert er.classify_pairs(comp, WEIGHTS, .5, .8).score[0] == pytest.approx(1.0)


def test_missingness_diagnostics_separate_mechanisms(db):
    C, *_ = db
    mcar = md.missingness_diagnostics(C, "phone", ["age"]).value[0]
    mnar = md.missingness_diagnostics(C, "annual_income", ["age"]).value[0]
    city_mar = md.missingness_diagnostics(C.assign(city=C.city.str.strip().str.lower().map(CITY_ALIASES)),
                                          "household_size", ["city"]).value[0]
    assert mcar < 2 and city_mar > 0.08


def test_imputation_scored_only_on_hidden_cells(db):
    _, _, _, truth = db
    X = truth["clean_numeric"][:1500]
    mask = np.random.default_rng(0).random(X.shape) < 0.1
    rep = md.evaluate_imputers(X, mask, 5, 0)
    assert set(rep.method) == {"MEDIAN", "KNN", "ITERATIVE"} and (rep.column == "OVERALL").sum() == 3
    filled, _ = md.simple_impute(np.where(mask, np.nan, X))
    assert np.allclose(filled[~mask], X[~mask])


def test_imputation_audit():
    orig = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, np.nan]})
    aug, audit = md.imputation_audit(orig, orig.fillna(0.0), ["a", "b"])
    assert len(audit) == 3 and aug["b_was_missing"].tolist() == [True, False, True]


def test_outlier_scores():
    x = np.array([1., 2, 3, 4, 100, np.nan])
    u = outliers.univariate_scores(x)
    assert np.allclose(u["z"][:5], zscore(x[:5])) and np.isnan(u["z"][5]) and u["iqr_upper"] < 100
    assert np.all(outliers.univariate_scores(np.ones(4))["modified_z"] == 0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    X[0] = 8
    s = outliers.mahalanobis_and_lof(X, 20)
    VI = np.linalg.inv(np.cov(X, rowvar=False))
    assert np.allclose(s["mahalanobis"], [distance.mahalanobis(r, X.mean(0), VI) for r in X])
    assert np.argmax(s["mahalanobis"]) == 0 and np.argmax(s["lof"]) == 0


def test_model_matrix_is_leak_free(db):
    C, *_ = db
    idx = np.random.default_rng(0).permutation(len(C))
    tr, te = np.sort(idx[:4000]), np.sort(idx[4000:])
    num = ["age", "annual_income", "household_size"]
    out = features.model_ready_matrices(C, num, ["city"], tr, te)
    assert np.allclose(out["train_medians"], C.iloc[tr][num].median())        # fitted on training rows only
    assert out["X_train"].shape[1] == out["X_test"].shape[1] == len(out["feature_names"])
    assert np.allclose(out["X_train"][:, :5].mean(0), 0, atol=1e-9)
    assert not np.allclose(out["X_test"][:, :5].mean(0), 0, atol=1e-6)
    unseen = C.iloc[te].copy(); unseen.iloc[0, unseen.columns.get_loc("city")] = "Atlantis"
    features.model_ready_matrices(pd.concat([C.iloc[tr], unseen]), num, ["city"], np.arange(len(tr)),
                                  np.arange(len(tr), len(tr) + len(te)))   # must not raise


def test_audit_summary_counts_both_flag_types(db):
    C, T, _, _ = db
    out = outliers.detect_outliers(C[["age", "annual_income", "household_size"]], T.amount, 0.02, 20)
    s = features.audit_summary({"table_rows": {}}, np.zeros((5, 2)), pd.DataFrame({"decision": ["match"]}),
                               pd.DataFrame(index=range(3)), pd.DataFrame(index=range(4)), out, {"feature_names": list("ab")})
    expected = (out["customer_mad_flags"].to_numpy().any(1) | out["customer_iqr_flags"].to_numpy().any(1)).sum() + \
               (out["transaction_mad_flags"] | out["transaction_iqr_flags"]).sum()
    assert s["flagged_outlier_count"] == expected and s["candidate_pair_count"] == 5
