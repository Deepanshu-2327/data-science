"""Missingness diagnostics, imputation comparison and an imputation audit trail."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

try:                                   # stable from scikit-learn 1.10
    from sklearn.impute import IterativeImputer
except ImportError:                    # older versions keep it behind an experimental flag
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer


def missingness_diagnostics(frame: pd.DataFrame, target: str, conditioning: list[str]) -> pd.DataFrame:
    """How strongly does missingness in `target` depend on observed columns?

    Numeric conditioning column -> |mean(observed rows) - mean(missing rows)|.
    Categorical column -> range of the target's missing rate across categories.
    A large value is evidence against MCAR. MNAR cannot be shown from the
    observed table alone, because the driver of missingness is itself unseen.
    """
    missing = frame[target].isna()
    rows = []
    for col in conditioning:
        if pd.api.types.is_numeric_dtype(frame[col]):
            value = abs(frame.loc[~missing, col].mean() - frame.loc[missing, col].mean())
            stat = "mean_difference"
        else:
            rates = missing.groupby(frame[col]).mean()
            value, stat = rates.max() - rates.min(), "target_missing_rate_range"
        rows.append({"conditioning_column": col, "statistic": stat, "value": float(value)})
    return pd.DataFrame(rows).sort_values("conditioning_column").reset_index(drop=True)


def simple_impute(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean-imputed, median-imputed); an all-missing column is kept (filled with 0)."""
    return (SimpleImputer(strategy="mean", keep_empty_features=True).fit_transform(X),
            SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X))


def knn_impute(X: np.ndarray, k: int) -> np.ndarray:
    return KNNImputer(n_neighbors=k).fit_transform(X)


def evaluate_imputers(X_complete: np.ndarray, mask: np.ndarray, k: int, random_state: int,
                      scale_first: bool = False) -> pd.DataFrame:
    """Hide known cells, impute them three ways, and score RMSE where the truth is known.

    With scale_first=True the matrix is standardised before imputation (and
    the result un-scaled), so that one large-valued column does not dominate
    KNN's distance.
    """
    X = X_complete.astype(float).copy()
    X[mask] = np.nan
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1
    imputers = {"MEDIAN": SimpleImputer(strategy="median"), "KNN": KNNImputer(n_neighbors=k),
                "ITERATIVE": IterativeImputer(random_state=random_state)}
    rows = []
    for name, imp in imputers.items():
        filled = imp.fit_transform((X - mu) / sd) * sd + mu if scale_first else imp.fit_transform(X)
        for c in range(X.shape[1]):
            m = mask[:, c]
            rmse = float(np.sqrt(np.mean((X_complete[m, c] - filled[m, c]) ** 2))) if m.any() else 0.0
            rows.append({"method": name, "column": str(c), "rmse": rmse})
        rows.append({"method": name, "column": "OVERALL",
                     "rmse": float(np.sqrt(np.mean((X_complete[mask] - filled[mask]) ** 2)))})
    return pd.DataFrame(rows).sort_values(["method", "column"]).reset_index(drop=True)


def imputation_audit(original: pd.DataFrame, imputed: pd.DataFrame, columns: list[str]):
    """Add <col>_was_missing flags and list every filled cell (row, column, old, new)."""
    augmented = imputed.copy()
    rows = []
    for col in columns:
        miss = original[col].isna().to_numpy()
        augmented[f"{col}_was_missing"] = miss
        for r in np.flatnonzero(miss):
            rows.append({"row_index": int(r), "column": col, "old_value": np.nan, "new_value": imputed[col].iloc[r]})
    audit = pd.DataFrame(rows, columns=["row_index", "column", "old_value", "new_value"])
    return augmented, audit.sort_values(["row_index", "column"]).reset_index(drop=True)
