"""Numeric dataset descriptors; no fitting, imputation, or test data required."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

CORRELATION_MAX_FEATURES = 100
CORRELATION_SEED = 42
FEATURE_COLUMNS = [
    "n_samples", "n_features", "n_classes", "numeric_ratio",
    "dimensionality_ratio", "missing_ratio", "features_with_missing_ratio",
    "max_feature_missing_ratio", "majority_class_ratio", "minority_class_ratio",
    "imbalance_ratio", "class_entropy",
    "mean_absolute_skewness", "mean_absolute_correlation",
]


def _finite_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def extract_meta_features(X_train: pd.DataFrame, y_train: pd.Series, *,
                          categorical_columns: list | None = None) -> dict:
    """Describe training data; explicit categorical columns override dtype inference.

    Undefined statistics remain NaN and require training-only imputation downstream.
    """
    if not isinstance(X_train, pd.DataFrame) or not isinstance(y_train, pd.Series):
        raise TypeError("Expected a pandas DataFrame and Series")
    if not X_train.index.equals(y_train.index):
        raise ValueError("X and y must have identical row indices")
    if y_train.isna().any():
        raise ValueError("Missing target labels are unsupported")

    if categorical_columns is not None and not set(categorical_columns) <= set(X_train.columns):
        raise ValueError("Unknown categorical columns")
    categorical_columns = set(categorical_columns or [])
    n, p = X_train.shape
    numeric_positions = [
        i for i, dtype in enumerate(X_train.dtypes)
        if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)
        and X_train.columns[i] not in categorical_columns
    ]
    numeric = X_train.iloc[:, numeric_positions].astype(float).replace(
        [np.inf, -np.inf], np.nan
    )
    missing_counts = X_train.isna().sum().to_numpy(copy=True)
    if numeric_positions:
        missing_counts[numeric_positions] = numeric.isna().sum().to_numpy()
    counts = y_train.value_counts()
    counts = counts[counts > 0]  
    probs = counts.to_numpy(dtype=float) / n if n else np.array([])
    k = len(numeric_positions)
    correlation = float("nan")
    if k >= 2 and n >= 2:
        selected = np.arange(k)
        if k > CORRELATION_MAX_FEATURES:
            selected = np.sort(np.random.default_rng(CORRELATION_SEED).choice(
                k, CORRELATION_MAX_FEATURES, replace=False
            ))
        matrix = numeric.iloc[:, selected].corr().to_numpy()
        correlation = _finite_mean(np.abs(matrix[np.triu_indices(len(selected), k=1)]))

    values = [
        n, p, len(counts),
        k / p if p else 0.0,
        p / n if n else 0.0,
        float(missing_counts.sum() / (n * p)) if n and p else 0.0,
        float((missing_counts > 0).sum() / p) if p else 0.0,
        float(missing_counts.max() / n) if n and p else 0.0,
        float(probs.max()) if probs.size else 0.0,
        float(probs.min()) if probs.size else 0.0,
        float(counts.max() / counts.min()) if len(counts) else 0.0,
        float(-(probs * np.log2(probs)).sum()) if probs.size else 0.0,
        _finite_mean(numeric.skew().abs()) if k else float("nan"),
        correlation,
    ]
    return dict(zip(FEATURE_COLUMNS, values, strict=True))
