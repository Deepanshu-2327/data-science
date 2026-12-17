"""Column- and database-level data-quality profiles."""
from __future__ import annotations

import numpy as np
import pandas as pd


def profile_column(frame: pd.DataFrame, column: str) -> dict:
    """Counts, range and (numeric columns only) mean / median / quartiles."""
    col = frame[column]
    observed = col.dropna()
    numeric = pd.api.types.is_numeric_dtype(col) and len(observed) > 0
    try:
        lo, hi = observed.min(), observed.max()
    except TypeError:          # mixed types cannot be ordered
        lo = hi = np.nan
    return {
        "non_missing": int(col.count()), "missing": int(col.isna().sum()), "distinct": int(col.nunique()),
        "min": lo, "max": hi,
        "mean": observed.mean() if numeric else np.nan,
        "median": observed.median() if numeric else np.nan,
        "q1": observed.quantile(0.25) if numeric else np.nan,
        "q3": observed.quantile(0.75) if numeric else np.nan,
    }


def top_categories(frame: pd.DataFrame, column: str, k: int) -> pd.DataFrame:
    """k most frequent non-missing values, ties broken lexicographically."""
    counts = frame[column].value_counts()
    out = pd.DataFrame({"value": counts.index, "count": counts.values})
    out["_key"] = out["value"].astype(str)
    return out.sort_values(["count", "_key"], ascending=[False, True]).drop(columns="_key").head(k)


def database_profile(customers: pd.DataFrame, transactions: pd.DataFrame, contacts: pd.DataFrame,
                     valid_age_range: tuple[int, int], email_regex: str) -> dict:
    """Baseline quality report taken before anything is changed."""
    tables = {"customers": customers, "transactions": transactions, "contacts": contacts}
    lo, hi = valid_age_range
    bad_age = customers["age"].notna() & ((customers["age"] < lo) | (customers["age"] > hi))
    bad_email = customers["email"].notna() & ~customers["email"].str.strip().str.match(email_regex, na=False)
    bad_dob = customers["dob"].notna() & pd.to_datetime(customers["dob"], errors="coerce").isna()
    bad_signup = customers["signup_date"].notna() & pd.to_datetime(customers["signup_date"], errors="coerce").isna()
    bad_amount = transactions["amount"].notna() & (transactions["amount"] < 0)
    bad_tx_date = transactions["transaction_date"].notna() & pd.to_datetime(transactions["transaction_date"], errors="coerce").isna()
    known = set(customers["customer_id"].dropna())
    return {
        "table_rows": {k: int(len(v)) for k, v in tables.items()},
        "missing_counts": {k: v.isna().sum().astype(int).to_dict() for k, v in tables.items()},
        "distinct_counts": {k: v.nunique().astype(int).to_dict() for k, v in tables.items()},
        "exact_duplicate_counts": {k: int(v.duplicated().sum()) for k, v in tables.items()},
        "invalid_customer_rows": np.flatnonzero(bad_age | bad_email | bad_dob | bad_signup),
        "invalid_transaction_rows": np.flatnonzero(bad_amount | bad_tx_date),
        "foreign_key_violations": {
            "transactions": np.flatnonzero(~transactions["customer_id"].isin(known)),
            "contacts": np.flatnonzero(~contacts["customer_id"].isin(known)),
        },
    }
