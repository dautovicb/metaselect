"""Rank, train and compare the five candidates on one uploaded table."""
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from xgboost import XGBRegressor

from .benchmark import ALGORITHMS
from .benchmark.execution import run_worker
from .benchmark.memory import check_matrix
from .datasets.splits import split_dataset
from .meta_evaluation import preprocess
from .meta_evaluation.metrics import candidate_order
from .meta_evaluation.regression import PARAMETERS
from .meta_evaluation.training_time import predict_seconds
from .meta_features import FEATURE_COLUMNS, extract_meta_features
from .supervised_features import MI_COLUMNS, extract_supervised_features

QUALITY_COLUMNS = FEATURE_COLUMNS + MI_COLUMNS
MAX_CLASSES = 50


def prepare(data, target, categorical, ignored=()):
    """Split the upload like the benchmark and describe its training rows."""
    # a row without an answer cannot be used for training or scoring.
    data = data.dropna(subset=[target]).reset_index(drop=True)
    y = data[target].astype(str)
    X = data.drop(columns=[target, *ignored])
    if y.nunique() > MAX_CLASSES:
        raise ValueError(f"{target} has {y.nunique()} classes. Pick a target with at most {MAX_CLASSES}.")
    train, test, _, _ = split_dataset(X, y)
    check_matrix(X, train, categorical)
    X_train, y_train = X.iloc[train], y.iloc[train]
    features = extract_meta_features(X_train, y_train, categorical_columns=categorical)
    supervised = extract_supervised_features(X_train, y_train, categorical_columns=categorical)
    features.update({name: supervised[name] for name in MI_COLUMNS})
    return X, y, train.tolist(), test.tolist(), features


def rank_algorithms(features, table):
    """Predict macro-F1 and fit time independently, keeping measured partial tasks."""
    rows = table.loc[table.status.eq("ok") & table.macro_f1.between(0, 1)]
    new = pd.DataFrame([features] * len(ALGORITHMS))
    new["algorithm"] = ALGORITHMS
    x_train, x_new = preprocess(rows[QUALITY_COLUMNS], new[QUALITY_COLUMNS])
    names = pd.get_dummies(rows["algorithm"], dtype=float)[list(ALGORITHMS)]
    model = XGBRegressor(**PARAMETERS)
    model.fit(np.column_stack((x_train, names)), rows["macro_f1"])
    scores = model.predict(np.column_stack((x_new, np.eye(len(ALGORITHMS))))).astype(float)
    order = candidate_order(scores)
    seconds = predict_seconds(table, new)
    return pd.DataFrame({"rank": range(1, len(order) + 1), "algorithm": np.array(ALGORITHMS)[order],
                         "predicted_macro_f1": scores[order].clip(0, 1),
                         "estimated_fit_seconds": seconds[order]})


def recommendations(ranking, tolerance_pp=2.0):
    """Choose from quality-ranked candidates, breaking time ties by quality."""
    if not 0 <= tolerance_pp <= 100:
        raise ValueError("Tolerance must be between 0 and 100 percentage points")
    best = ranking.iloc[0]
    gap = 100 * (best.predicted_macro_f1 - ranking.predicted_macro_f1)
    eligible = ranking.loc[gap <= tolerance_pp + 1e-10]
    fastest = ranking.loc[ranking.estimated_fit_seconds.idxmin()]
    tradeoff = eligible.loc[eligible.estimated_fit_seconds.idxmin()]
    return best, fastest, tradeoff


def unusual_features(features, table):
    """List meta-features outside the range the regressor has seen."""
    return [name for name in QUALITY_COLUMNS
            if features[name] < table[name].min() or features[name] > table[name].max()]


def train_models(X, y, train, test, categorical, timeout):
    """Yield each candidate's outcome from the benchmark worker."""
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "data.pkl").write_bytes(pickle.dumps((X, y, train, test)))
        row = {"categorical_columns": json.dumps(categorical)}
        for name in ALGORITHMS:
            yield name, run_worker(folder, dict(row=row, algorithm=name, config={}), timeout)


def compare(outcomes, ranking):
    """Build one row per candidate, best measured macro-F1 first."""
    places = ranking.set_index("algorithm")["rank"]
    rows = []
    for name, result in outcomes.items():
        row = {"algorithm": name, "predicted_rank": places[name]}
        if result["status"] == "ok":
            true, guess = result["predictions"]["y_true"], result["predictions"]["y_pred"]
            row.update(macro_f1=result["macro_f1"], accuracy=accuracy_score(true, guess),
                       fit_seconds=result["fit_seconds"],
                       prediction_seconds=result["prediction_seconds"])
        rows.append(row)
    columns = ["algorithm", "predicted_rank", "macro_f1", "accuracy",
               "fit_seconds", "prediction_seconds"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    return table.sort_values("macro_f1", ascending=False, ignore_index=True)


def class_scores(result):
    """Return precision, recall and F1 for every training class."""
    true, guess = result["predictions"]["y_true"], result["predictions"]["y_pred"]
    labels = result["training_labels"]
    values = precision_recall_fscore_support(true, guess, labels=labels, zero_division=0)
    return pd.DataFrame(dict(zip(["precision", "recall", "f1", "test_rows"], values)),
                        index=pd.Index(labels, name="class")).reset_index()


def answers(result):
    """Return the real answer, the guess and an error flag for each test row."""
    saved = result["predictions"]
    rows = pd.DataFrame({"actual": saved["y_true"], "predicted": saved["y_pred"]},
                        index=saved["test_positions"])
    rows["wrong"] = rows["actual"] != rows["predicted"]
    return rows


def error_rate(values, wrong, bins=5):
    """Return the share of wrong predictions per value range or category."""
    numeric = pd.api.types.is_numeric_dtype(values)
    groups = values
    if numeric and values.nunique() > bins:
        groups = pd.qcut(values, bins, duplicates="drop")
    # pandas keeps gaps as missing here, and groupby would then drop those rows.
    groups = groups.astype(str).fillna("missing")
    if numeric:
        order = values.groupby(groups).min().sort_values().index
    else:
        # rare categories have too few test rows for a useful rate.
        order = groups.value_counts().index[:10]
    rates = wrong.groupby(groups).agg(error_rate="mean", rows="size")
    return rates.loc[order].rename_axis("value").reset_index()
