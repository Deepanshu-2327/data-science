"""Univariate (z, modified z, Tukey) and multivariate (Mahalanobis, LOF) outlier scores."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor


def univariate_scores(x: np.ndarray) -> dict:
    """z-scores, MAD-based modified z-scores and Tukey fences. NaNs stay NaN."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    obs = x[ok]
    z, mz = np.full_like(x, np.nan), np.full_like(x, np.nan)
    if obs.size == 0:
        return {"z": z, "modified_z": mz, "iqr_lower": np.nan, "iqr_upper": np.nan}
    sd = obs.std()
    z[ok] = 0.0 if sd == 0 else (obs - obs.mean()) / sd
    med = np.median(obs)
    mad = np.median(np.abs(obs - med))
    mz[ok] = 0.0 if mad == 0 else 0.6745 * (obs - med) / mad
    q1, q3 = np.percentile(obs, [25, 75])
    return {"z": z, "modified_z": mz, "iqr_lower": float(q1 - 1.5 * (q3 - q1)), "iqr_upper": float(q3 + 1.5 * (q3 - q1))}


def _mad_flags(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = 0.6745 * np.abs(X - med) / mad
    return np.where(np.isfinite(score) & (mad > 0), score > 3.5, False)


def _iqr_flags(X: np.ndarray) -> np.ndarray:
    q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
    iqr = q3 - q1
    with np.errstate(invalid="ignore"):
        return (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)


def mahalanobis_and_lof(X: np.ndarray, n_neighbors: int) -> dict:
    """Classical Mahalanobis distance (sample mean / covariance) and LOF, after median imputation."""
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    diff = Xi - Xi.mean(0)
    inv = np.linalg.pinv(np.cov(Xi, rowvar=False))
    maha = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv, diff))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors).fit(Xi)
    return {"mahalanobis": maha, "lof": -lof.negative_outlier_factor_}


def detect_outliers(customers_numeric: pd.DataFrame, amounts: pd.Series,
                    contamination: float, n_neighbors: int) -> dict:
    """Flag candidates; never delete. Robust (MCD) Mahalanobis + LOF on customer features."""
    C = customers_numeric.to_numpy(float)
    a = np.asarray(amounts, float)[:, None]
    Ci = SimpleImputer(strategy="median").fit_transform(C)
    env = EllipticEnvelope(contamination=contamination, random_state=42).fit(Ci)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination).fit(Ci)
    return {
        "customer_mad_flags": pd.DataFrame(_mad_flags(C), columns=customers_numeric.columns),
        "customer_iqr_flags": pd.DataFrame(_iqr_flags(C), columns=customers_numeric.columns),
        "transaction_mad_flags": _mad_flags(a)[:, 0],
        "transaction_iqr_flags": _iqr_flags(a)[:, 0],
        "mahalanobis_scores": np.sqrt(env.mahalanobis(Ci)),
        "lof_scores": -lof.negative_outlier_factor_,
    }
