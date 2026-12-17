"""End-to-end cleaning of the dirty customer database, scored against ground truth.

Writes results/cleaning.json and figures/cleaning_*.png.  python demos/data_cleaning.py
"""
import json
import time

import numpy as np

from _style import RES, SERIES, plt, save
from dsalgo.cleaning import entity_resolution as er, features, missing_data as md, outliers, profiling
from dsalgo.datasets.customers import CITY_ALIASES, make_customer_database

WEIGHTS = {"name_sim": .30, "email_sim": .25, "phone_agree": .20, "city_agree": .10, "dob_agree": .15}
LOWER, UPPER = 0.58, 0.80


def main():
    C, T, K, truth = make_customer_database()
    gold = truth["duplicate_pairs"]
    out = {"rows": {"customers": len(C), "transactions": len(T), "contacts": len(K)},
           "true_entities": int(len(set(truth["entity_ids"]))), "true_duplicate_pairs": int(len(gold))}

    prof = profiling.database_profile(C, T, K, (0, 120), r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    out["profile"] = {"invalid_customer_rows": int(len(prof["invalid_customer_rows"])),
                      "invalid_transaction_rows": int(len(prof["invalid_transaction_rows"])),
                      "fk_violations": {k: int(len(v)) for k, v in prof["foreign_key_violations"].items()},
                      "exact_duplicates": prof["exact_duplicate_counts"]}

    t0 = time.perf_counter()
    std = er.standardize_customers(C, CITY_ALIASES)
    out["standardisation"] = {"distinct_cities": [int(C.city.nunique()), int(std.city.nunique())],
                              "distinct_phones": [int(C.phone.nunique()), int(std.phone.nunique())]}
    pairs = er.candidate_pairs(std)
    out["blocking"] = er.pair_metrics(pairs, gold, len(std))
    comp = er.compare_pairs(std, pairs)
    dec = er.classify_pairs(comp, WEIGHTS, LOWER, UPPER)
    labels, golden = er.resolve_entities(std, dec)
    out["pipeline_seconds"] = round(time.perf_counter() - t0, 2)
    match = dec.loc[dec.decision == "match", ["i", "j"]].to_numpy()
    out["matching"] = {**er.pair_metrics(match, gold, len(std)), **dec.decision.value_counts().to_dict(),
                       "entities_found": int(len(golden))}
    from sklearn.metrics import adjusted_rand_score
    out["matching"]["entity_ARI"] = adjusted_rand_score(truth["entity_ids"], labels)

    # Threshold sweep: what the upper threshold trades off.
    gold_set = set(map(tuple, gold.tolist()))
    is_dup = np.array([(i, j) in gold_set for i, j in zip(dec.i, dec.j)])
    ths = np.round(np.arange(0.60, 0.97, 0.02), 2)
    sweep = []
    for t in ths:
        pred = dec.score.to_numpy() >= t
        tp = int((pred & is_dup).sum())
        p, r = tp / max(pred.sum(), 1), tp / len(gold)
        sweep.append({"threshold": float(t), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12)})
    out["threshold_sweep"] = sweep

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    bins = np.linspace(0, 1, 51)
    ax.hist(dec.score[~is_dup], bins=bins, color=SERIES[0], label="different people", rwidth=.9)
    ax.hist(dec.score[is_dup], bins=bins, color=SERIES[1], label="same person", rwidth=.9)
    ax.set_yscale("log")
    for x, name in [(LOWER, "review"), (UPPER, "match")]:
        ax.axvline(x, color="#6b6b6b", lw=1, ls="--")
        ax.text(x + .01, .96, name, fontsize=8, color="#6b6b6b", transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel("weighted match score"); ax.set_ylabel("candidate pairs (log)")
    ax.set_title(f"{len(pairs):,} blocked candidate pairs", loc="left"); ax.legend(loc="upper left")
    ax = axes[1]
    for key, col in [("precision", SERIES[0]), ("recall", SERIES[1]), ("f1", SERIES[2])]:
        v = [s[key] for s in sweep]
        ax.plot(ths, v, color=col)
        ax.annotate(key.upper() if key == "f1" else key, (ths[-1], v[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.axvline(UPPER, color="#6b6b6b", lw=1, ls="--")
    ax.set_xlim(ths[0], ths[-1] + .06); ax.set_ylim(.7, 1.01)
    ax.set_xlabel("match threshold"); ax.set_title("Pairwise quality vs threshold", loc="left")
    fig.tight_layout()
    save(fig, "cleaning_entity_resolution.png")

    # Missingness and imputation.
    city = C.assign(city=C.city.str.strip().str.lower().map(CITY_ALIASES))
    out["missingness"] = {t: md.missingness_diagnostics(city, t, ["age", "city"]).set_index("conditioning_column").value.round(3).to_dict()
                          for t in ("phone", "household_size", "annual_income")}
    X = truth["clean_numeric"]
    rows = np.random.default_rng(0).choice(len(X), 1500, replace=False)
    mask = np.random.default_rng(1).random((1500, 3)) < 0.10
    raw = md.evaluate_imputers(X[rows], mask, 5, 0)
    scaled = md.evaluate_imputers(X[rows], mask, 5, 0, scale_first=True)
    out["imputation_rmse"] = {
        "raw": raw.pivot(index="method", columns="column", values="rmse").round(2).to_dict("index"),
        "standardised_first": scaled.pivot(index="method", columns="column", values="rmse").round(2).to_dict("index")}

    filled = C.copy()
    num = ["age", "annual_income", "household_size"]
    filled[num] = md.simple_impute(C[num].to_numpy(float))[1]
    _, audit = md.imputation_audit(C, filled, num)
    det = outliers.detect_outliers(C[num], T.amount, 0.02, 20)
    idx = np.random.default_rng(2).permutation(len(C))
    model = features.model_ready_matrices(std, num, ["city"], np.sort(idx[:4500]), np.sort(idx[4500:]))
    out["audit"] = features.audit_summary(prof, pairs, dec, golden, audit, det, model)
    out["outliers"] = {"customer_mad_flags": det["customer_mad_flags"].sum().astype(int).to_dict(),
                       "customer_iqr_flags": det["customer_iqr_flags"].sum().astype(int).to_dict(),
                       "transaction_mad": int(det["transaction_mad_flags"].sum()),
                       "transaction_iqr": int(det["transaction_iqr_flags"].sum())}

    json.dump(out, open(RES / "cleaning.json", "w"), indent=2, default=float)
    print(json.dumps({k: out[k] for k in ("blocking", "matching", "imputation_rmse", "audit", "pipeline_seconds")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
