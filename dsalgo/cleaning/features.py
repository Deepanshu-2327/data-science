"""Scaling / power transforms, a leak-free model matrix, and the end-to-end audit summary."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler


def transform_bundle(X: np.ndarray) -> dict:
    """Median-impute, then min-max, z-score, robust and (unstandardised) Yeo-Johnson versions."""
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    return {"minmax": MinMaxScaler().fit_transform(Xi), "zscore": StandardScaler().fit_transform(Xi),
            "robust": RobustScaler().fit_transform(Xi),
            "yeojohnson": PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(Xi)}


def model_ready_matrices(frame: pd.DataFrame, numeric: list[str], categorical: list[str],
                         train_idx: np.ndarray, test_idx: np.ndarray) -> dict:
    """Split first, then fit every transformation on training rows only.

    Numeric: median imputation -> two engineered features (row mean, and the
    product of the first two columns) -> standardisation. Categorical: one-hot
    encoding that ignores categories unseen in training. Test rows only ever
    pass through transformers already fitted on the training rows.
    """
    train, test = frame.iloc[train_idx], frame.iloc[test_idx]
    imputer = SimpleImputer(strategy="median").fit(train[numeric])

    def numeric_block(part):
        v = imputer.transform(part[numeric])
        return np.column_stack([v, v.mean(1), v[:, 0] * v[:, 1]])

    scaler = StandardScaler().fit(numeric_block(train))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[categorical].astype(str))

    def build(part):
        return np.hstack([scaler.transform(numeric_block(part)), encoder.transform(part[categorical].astype(str))])

    names = numeric + ["row_mean", f"{numeric[0]}_x_{numeric[1]}"] + list(encoder.get_feature_names_out(categorical))
    return {"X_train": build(train), "X_test": build(test), "feature_names": names,
            "train_medians": imputer.statistics_, "train_scaler_center": scaler.mean_}


def audit_summary(profile: dict, pairs: np.ndarray, decisions: pd.DataFrame, golden: pd.DataFrame,
                  imputation_log: pd.DataFrame, outliers: dict, model_info: dict) -> dict:
    """One dictionary that records what each cleaning stage did."""
    cust = (outliers["customer_mad_flags"].to_numpy().any(1) | outliers["customer_iqr_flags"].to_numpy().any(1))
    tx = np.asarray(outliers["transaction_mad_flags"], bool) | np.asarray(outliers["transaction_iqr_flags"], bool)
    return {
        "baseline_rows": profile["table_rows"],
        "candidate_pair_count": int(len(pairs)),
        "match_pair_count": int((decisions["decision"] == "match").sum()),
        "review_pair_count": int((decisions["decision"] == "review").sum()),
        "golden_entity_count": int(len(golden)),
        "imputed_cell_count": int(len(imputation_log)),
        "flagged_outlier_count": int(cust.sum() + tx.sum()),
        "model_feature_count": int(len(model_info["feature_names"])),
    }
