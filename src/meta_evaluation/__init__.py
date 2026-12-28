"""Grouped cross-validation for algorithm recommendation."""

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT
from ..meta_features import FEATURE_COLUMNS
from .folds import KEYS, assign_folds, check_results
from .metrics import split_metrics, summarize


def preprocess(train, test):
    """Fit preprocessing on training data and transform both sets."""

    # Create a fresh preprocessing pipeline for each fold.
    pipeline = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ),
        StandardScaler()
    )

    # Learn preprocessing parameters from training data only.
    x_train = pipeline.fit_transform(train)

    # Apply the learned parameters to unseen data.
    x_test = pipeline.transform(test)

    return x_train, x_test


def validate_plan(plan, n_folds):
    # Validate the saved fold assignments.
    expected = assign_folds(plan, n_folds)

    saved = plan[KEYS + ["fold"]].sort_values(
        SPLIT, ignore_index=True
    )

    if not expected.equals(saved):
        raise ValueError("Unexpected fold assignments")


def evaluate(plan, table, model_factory, *, predict_scores=True, n_folds=5):
    """Evaluate a fresh recommender on each held-out fold."""

    validate_plan(plan, n_folds)

    # Keep only complete five-way comparisons.
    rows, issues = check_results(plan, table)

    missing = sorted(set(plan["fold"]) - set(rows["fold"]))

    if missing:
        raise ValueError(
            f"No complete test splits in folds {missing}"
        )

    # Keep one set of meta-features per split.
    info = rows[KEYS + ["fold"] + FEATURE_COLUMNS].drop_duplicates()

    if info.duplicated(SPLIT).any():
        raise ValueError(
            "Inconsistent meta-features for the same split"
        )

    info = info.reset_index(drop=True)

    features = info[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    # Reshape observed scores into one row per split.
    scores = rows.pivot(
        index=SPLIT,
        columns="algorithm",
        values="macro_f1"
    )

    # Align target scores with the feature rows.
    index = pd.MultiIndex.from_frame(info[SPLIT])

    targets = scores.loc[
        index, list(ALGORITHMS)
    ].to_numpy(dtype=float)

    results = []

    # Hold out each fold once.
    for fold in range(1, n_folds + 1):

        test = info["fold"].eq(fold).to_numpy()
        train = ~test

        # Fit preprocessing on training folds only.
        x_train, x_test = preprocess(
            features.loc[train],
            features.loc[test]
        )

        # Create and train a fresh model.
        model = model_factory()

        model.fit(x_train, targets[train])

        # Predict candidate scores or ranking values.
        predictions = np.asarray(
            model.predict(x_test),
            dtype=float
        )

        if predictions.shape != targets[test].shape:
            raise ValueError(
                "Expected five predictions per test split"
            )

        # Calculate metrics for each held-out split.
        for i, prediction in zip(
            info.index[test], predictions, strict=True
        ):

            metrics = split_metrics(
                targets[i],
                prediction,
                predict_scores=predict_scores
            )

            record = info.loc[i, KEYS + ["fold"]].to_dict()

            record.update(metrics)

            results.append(record)

    return pd.DataFrame(results).sort_values(
        SPLIT, ignore_index=True
    ), issues
