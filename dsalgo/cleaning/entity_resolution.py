"""Record linkage: standardise -> block -> compare -> score -> cluster -> golden records."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein


# ------------------------------------------------------------ standardisation
def _norm_text(value):
    if pd.isna(value):
        return np.nan
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).lower()


def _norm_phone(value):
    if pd.isna(value):
        return np.nan
    digits = re.sub(r"\D", "", str(value))
    return digits[-10:] if digits else np.nan


def standardize_customers(frame: pd.DataFrame, city_aliases: dict[str, str]) -> pd.DataFrame:
    """Make fields comparable without deciding which rows are the same person.

    Unicode-normalise and collapse whitespace; lower-case names and e-mails;
    keep the last ten phone digits; map city variants to a canonical name;
    re-format dates as ISO. Missing values stay missing; input is not modified.
    """
    out = frame.copy()
    for col in ("name", "email"):
        if col in out:
            out[col] = out[col].map(_norm_text)
    if "phone" in out:
        out["phone"] = out["phone"].map(_norm_phone)
    if "city" in out:
        lookup = {a.strip().lower(): c for a, c in city_aliases.items()}
        lookup.update({c.strip().lower(): c for c in city_aliases.values()})

        def city(v):
            if pd.isna(v):
                return np.nan
            text = " ".join(unicodedata.normalize("NFKC", str(v)).split())
            return lookup.get(text.lower(), text)
        out["city"] = out["city"].map(city)
    for col in ("dob", "signup_date"):
        if col in out:
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


# ------------------------------------------------------------------- blocking
def candidate_pairs(std: pd.DataFrame) -> np.ndarray:
    """Union of two blocking passes, returned as sorted (i, j) with i < j.

    Pass 1: same canonical city and same birth year.
    Pass 2: same last four phone digits (missing phones skipped).
    Only rows sharing a block are ever compared, avoiding the O(n^2) all-pairs scan.
    """
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, (city, dob) in enumerate(zip(std["city"], std["dob"])):
        if pd.notna(city) and pd.notna(dob):
            blocks[("cy", city, str(dob)[:4])].append(i)
    for i, phone in enumerate(std["phone"]):
        if pd.notna(phone) and len(str(phone)) >= 4:
            blocks[("ph", str(phone)[-4:])].append(i)
    pairs = {p for members in blocks.values() if len(members) > 1 for p in combinations(members, 2)}
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


# ----------------------------------------------------------------- comparison
def compare_pairs(std: pd.DataFrame, pairs: np.ndarray) -> pd.DataFrame:
    """Per-field evidence for each pair. A missing field gives NaN (no evidence), not 0."""
    cols = ["i", "j", "name_sim", "email_sim", "phone_agree", "city_agree", "dob_agree"]
    if len(pairs) == 0:
        return pd.DataFrame(columns=cols)
    name, email, phone, city, dob = (std[c].tolist() for c in ("name", "email", "phone", "city", "dob"))

    def both(a, b):
        return not (pd.isna(a) or pd.isna(b))

    rows = []
    for i, j in pairs.tolist():
        rows.append((i, j,
                     JaroWinkler.similarity(name[i], name[j]) if both(name[i], name[j]) else np.nan,
                     Levenshtein.normalized_similarity(email[i], email[j]) if both(email[i], email[j]) else np.nan,
                     float(phone[i] == phone[j]) if both(phone[i], phone[j]) else np.nan,
                     float(city[i] == city[j]) if both(city[i], city[j]) else np.nan,
                     float(dob[i] == dob[j]) if both(dob[i], dob[j]) else np.nan))
    return pd.DataFrame(rows, columns=cols)


def classify_pairs(comparisons: pd.DataFrame, weights: dict[str, float],
                   lower: float, upper: float) -> pd.DataFrame:
    """Weighted mean over the fields actually observed, then match / review / nonmatch."""
    if comparisons.empty:
        return pd.DataFrame(columns=["i", "j", "score", "decision"])
    cols = list(weights)
    w = pd.Series(weights)
    num = (comparisons[cols].fillna(0.0) * w).sum(axis=1)
    den = (comparisons[cols].notna() * w).sum(axis=1)
    score = np.where(den > 0, num / den.where(den > 0, 1), 0.0)
    decision = np.where(score >= upper, "match", np.where(score >= lower, "review", "nonmatch"))
    return pd.DataFrame({"i": comparisons["i"].to_numpy(), "j": comparisons["j"].to_numpy(),
                         "score": score, "decision": decision})


# ----------------------------------------------------------------- clustering
def _components(n: int, edges) -> list[list[int]]:
    """Connected components with union-find (iterative, so no recursion limit)."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = defaultdict(list)
    for v in range(n):
        groups[find(v)].append(v)
    return sorted(groups.values(), key=lambda g: g[0])


def _pick_string(values: pd.Series):
    """Most frequent value; ties -> longer string, then lexicographically smaller."""
    counts = values.dropna().astype(str).value_counts()
    if counts.empty:
        return np.nan
    return min(counts.index, key=lambda s: (-counts[s], -len(s), s))


def resolve_entities(std: pd.DataFrame, decisions: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Merge accepted matches into entities and build one golden record per entity.

    Labels are consecutive from 0 in order of each entity's smallest row index.
    Golden records take the median of numeric fields and the modal string, and
    keep cluster_size and source_row_ids for provenance.
    """
    matches = decisions.loc[decisions["decision"] == "match", ["i", "j"]].to_numpy(int)
    comps = _components(len(std), matches)
    labels = np.empty(len(std), dtype=int)
    golden = []
    for cid, members in enumerate(comps):
        labels[members] = cid
        sub = std.iloc[members]
        rec = {c: (float(sub[c].median()) if sub[c].notna().any() else np.nan)
               if pd.api.types.is_numeric_dtype(std[c]) else _pick_string(sub[c]) for c in std.columns}
        rec["cluster_size"] = len(members)
        rec["source_row_ids"] = members
        golden.append(rec)
    return labels, pd.DataFrame(golden)


# ----------------------------------------------------------------- evaluation
def pair_metrics(predicted: np.ndarray, gold: np.ndarray, n_rows: int) -> dict:
    """Reduction ratio, pair completeness (recall) and precision of a pair set."""
    p = set(map(tuple, np.asarray(predicted).reshape(-1, 2).tolist()))
    g = set(map(tuple, np.asarray(gold).reshape(-1, 2).tolist()))
    tp = len(p & g)
    total = n_rows * (n_rows - 1) // 2
    return {"pairs": len(p), "all_pairs": total, "reduction_ratio": 1 - len(p) / total,
            "recall": tp / len(g) if g else 1.0, "precision": tp / len(p) if p else 1.0}
