"""Numeric dataset descriptors; no fitting, imputation, or test data required."""

import numpy as np
import pandas as pd

from .columns import finite_numbers, split_columns

CORRELATION_MAX_FEATURES = 100
CORRELATION_SEED = 42
# every dataset answers these same 14 questions. a customer table and a flower
# table can share a description even when they have no input columns in common.
# later, each algorithm's measured score is paired with this description.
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

    # each row here is one training example. the function returns one description
    # for the whole training table, regardless of how many rows it contains.
    n, p = X_train.shape
    # use the same column rules here so the summary describes the inputs the models will see.
    positions, _ = split_columns(X_train, categorical_columns)
    numeric = finite_numbers(X_train.iloc[:, positions])
    # count gaps before filling them. an empty column and scattered gaps can
    # affect models differently even if both tables have 10 percent missing cells.
    missing_counts = X_train.isna().sum().to_numpy(copy=True)
    if positions:
        missing_counts[positions] = numeric.isna().sum().to_numpy()
    # these questions need known training answers. for 90 stays and 10 cancellations,
    # the largest class has a share of 0.9 and outnumbers the smallest by 9 to 1.
    counts = y_train.value_counts()
    counts = counts[counts > 0]  
    probs = counts.to_numpy(dtype=float) / n if n else np.array([])
    k = len(positions)
    correlation = float("nan")
    if k >= 2 and n >= 2:
        selected = np.arange(k)
        # checking every pair gets expensive in wide tables. a fixed sample makes
        # this summary repeatable without comparing every pair of columns.
        if k > CORRELATION_MAX_FEATURES:
            selected = np.sort(np.random.default_rng(CORRELATION_SEED).choice(
                k, CORRELATION_MAX_FEATURES, replace=False
            ))
        # this measures whether input columns move together. even a random column
        # counts as an input here. these summaries cannot tell us if it predicts the answer.
        matrix = numeric.iloc[:, selected].corr().to_numpy()
        correlation = _finite_mean(np.abs(matrix[np.triu_indices(len(selected), k=1)]))

    values = [
        n, p, len(counts),
        # ratios let us compare tables of different sizes. 7 numeric columns out
        # of 10 and 70 out of 100 both give a numeric share of 0.7.
        k / p if p else 0.0,
        p / n if n else 0.0,
        float(missing_counts.sum() / (n * p)) if n and p else 0.0,
        float((missing_counts > 0).sum() / p) if p else 0.0,
        float(missing_counts.max() / n) if n and p else 0.0,
        float(probs.max()) if probs.size else 0.0,
        float(probs.min()) if probs.size else 0.0,
        float(counts.max() / counts.min()) if len(counts) else 0.0,
        # entropy uses every class share. it is larger when answers are more evenly
        # spread across the same number of classes.
        float(-(probs * np.log2(probs)).sum()) if probs.size else 0.0,
        # skew measures how far a distribution stretches to one side. absolute
        # values keep a left-skewed column from cancelling out a right-skewed one.
        _finite_mean(numeric.skew().abs()) if k else float("nan"),
        correlation,
    ]
    return dict(zip(FEATURE_COLUMNS, values, strict=True))
