"""Predict macro-F1 for each dataset and candidate with one shared regressor."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT
from ..meta_features import FEATURE_COLUMNS
from . import preprocess, validate_plan
from .folds import KEYS, candidate_rows
from .metrics import candidate_order, split_metrics


PARAMETERS = {
    "objective": "reg:squarederror",
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 1,
}


def evaluate_regression(plan, table, *, n_folds=5):
    """Return held-out candidate predictions and complete-split metrics."""
    validate_plan(plan, n_folds)
    rows, _ = candidate_rows(plan, table)

    # A missing result still needs the same features as its four siblings.
    features = table[SPLIT + FEATURE_COLUMNS].drop_duplicates()
    if features.duplicated(SPLIT).any():
        raise ValueError("Inconsistent meta-features for the same split")
    if len(features) != len(plan):
        raise ValueError("Missing meta-feature rows for planned splits")

    predictions = rows[KEYS + ["fold", "algorithm", "macro_f1"]].merge(
        features, on=SPLIT, validate="many_to_one"
    )
    x = predictions[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    # Fixed vocabulary, including candidates with no successful training runs.
    identity = pd.get_dummies(predictions["algorithm"], dtype=float)[list(ALGORITHMS)]
    y = predictions["macro_f1"]
    predictions["predicted_macro_f1"] = np.nan
    for fold in range(1, n_folds + 1):
        test = predictions["fold"].eq(fold)
        train = ~test & y.notna()
        if not train.any():
            raise ValueError(f"No successful training runs for fold {fold}")
        x_train, x_test = preprocess(x.loc[train], x.loc[test])
        model = XGBRegressor(**PARAMETERS)
        model.fit(np.column_stack((x_train, identity.loc[train])), y.loc[train])
        predictions.loc[test, "predicted_macro_f1"] = model.predict(
            np.column_stack((x_test, identity.loc[test]))
        )

    predictions = predictions.drop(columns=FEATURE_COLUMNS)
    results = []
    # candidate_rows expands each split in benchmark order.
    for _, split in predictions.groupby(SPLIT, sort=False):
        scores = split["predicted_macro_f1"].to_numpy(dtype=float)
        order = candidate_order(scores)
        predictions.loc[split.index[order], "rank"] = np.arange(1, len(order) + 1)
        predictions.loc[split.index, "recommendation"] = ALGORITHMS[order[0]]
        if split["macro_f1"].notna().all():
            record = split.iloc[0][KEYS + ["fold"]].to_dict()
            record.update(split_metrics(split["macro_f1"], scores))
            results.append(record)

    predictions["rank"] = predictions["rank"].astype(int)
    return predictions.sort_values(SPLIT + ["rank"], ignore_index=True), pd.DataFrame(results)


def score_errors(predictions):
    """Pool errors over all measured candidates, including partial splits."""
    errors = (predictions["predicted_macro_f1"] - predictions["macro_f1"]).dropna()
    return {
        "measured": len(errors),
        "excluded": len(predictions) - len(errors),
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean()),
    }
