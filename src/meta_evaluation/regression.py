"""Predict macro-F1 for each dataset and candidate with one shared regressor."""

from functools import partial

import numpy as np
from xgboost import XGBRegressor

from ..meta_dataset import SPLIT
from ..meta_features import FEATURE_COLUMNS
from . import validate_plan
from .candidates import TREE_PARAMETERS, evaluate_candidates
from .folds import KEYS, candidate_rows


PARAMETERS = {**TREE_PARAMETERS, "objective": "reg:squarederror"}


def evaluate_regression(plan, table, *, n_folds=5, feature_columns=FEATURE_COLUMNS, on_fold=None):
    """Return held-out candidate predictions and complete-split metrics."""
    validate_plan(plan, n_folds)
    rows, _ = candidate_rows(plan, table)

    # A missing result still needs the same features as its four siblings.
    features = table[SPLIT + feature_columns].drop_duplicates()
    if features.duplicated(SPLIT).any():
        raise ValueError("Inconsistent meta-features for the same split")
    if len(features) != len(plan):
        raise ValueError("Missing meta-feature rows for planned splits")

    predictions = rows[KEYS + ["fold", "algorithm", "macro_f1"]].merge(
        features, on=SPLIT, validate="many_to_one"
    )
    return evaluate_candidates(
        predictions, partial(XGBRegressor, **PARAMETERS), n_folds=n_folds,
        feature_columns=feature_columns, on_fold=on_fold, ranking=False
    )


def score_errors(predictions):
    """Pool errors over all measured candidates, including partial splits."""
    errors = (predictions["predicted_macro_f1"] - predictions["macro_f1"]).dropna()
    return {
        "measured": len(errors),
        "excluded": len(predictions) - len(errors),
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean()),
    }
