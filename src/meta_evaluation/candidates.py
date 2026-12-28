"""Grouped evaluation for models with one input row per candidate."""

import numpy as np
import pandas as pd

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT
from ..meta_features import FEATURE_COLUMNS
from . import preprocess
from .folds import KEYS
from .metrics import candidate_order, split_metrics


TREE_PARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 1,
}


def evaluate_candidates(predictions, model_factory, *, n_folds, ranking, feature_columns=FEATURE_COLUMNS, on_fold=None):
    """Fit a fresh model per fold on candidates in benchmark order."""
    output = "ranking_score" if ranking else "predicted_macro_f1"
    x = predictions[feature_columns].replace([np.inf, -np.inf], np.nan)
    # Fixed vocabulary, including candidates with no successful training runs.
    identity = pd.get_dummies(predictions["algorithm"], dtype=float)[list(ALGORITHMS)]
    y = predictions["macro_f1"]
    predictions[output] = np.nan
    for fold in range(1, n_folds + 1):
        test = predictions["fold"].eq(fold)
        train = ~test & y.notna()
        if not train.any():
            raise ValueError(f"No successful training runs for fold {fold}")
        x_train, x_test = preprocess(x.loc[train], x.loc[test])
        model = model_factory()
        inputs = np.column_stack((x_train, identity.loc[train]))
        if ranking:
            # check_results preserves contiguous five-row blocks per split.
            # The group sizes delimit queries, independent of dataset families.
            groups = predictions.loc[train].groupby(SPLIT, sort=False).size()
            model.fit(inputs, y.loc[train], group=groups.to_numpy())
        else:
            model.fit(inputs, y.loc[train])
        inputs_test = np.column_stack((x_test, identity.loc[test]))
        predictions.loc[test, output] = model.predict(inputs_test)
        if on_fold is not None:
            on_fold(model, inputs_test, predictions.loc[test])

    predictions = predictions.drop(columns=feature_columns)
    results = []
    # candidate_rows expands each split in benchmark order.
    for _, split in predictions.groupby(SPLIT, sort=False):
        scores = split[output].to_numpy(dtype=float)
        order = candidate_order(scores)
        predictions.loc[split.index[order], "rank"] = np.arange(1, len(order) + 1)
        predictions.loc[split.index, "recommendation"] = ALGORITHMS[order[0]]
        if split["macro_f1"].notna().all():
            record = split.iloc[0][KEYS + ["fold"]].to_dict()
            record.update(split_metrics(split["macro_f1"], scores, predict_scores=not ranking))
            results.append(record)

    predictions["rank"] = predictions["rank"].astype(int)
    return predictions.sort_values(SPLIT + ["rank"], ignore_index=True), pd.DataFrame(results)
