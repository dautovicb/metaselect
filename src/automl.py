"""Rank, train and compare the five candidates on one uploaded table."""
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from xgboost import XGBRanker, XGBRegressor

from . import validation
from .benchmark import ALGORITHMS
from .benchmark.execution import run_worker
from .benchmark.memory import check_matrix
from .datasets.splits import SPLIT_SEED, split_dataset
from .meta_dataset import SPLIT
from .meta_evaluation import preprocess
from .meta_evaluation.metrics import candidate_order
from .meta_evaluation.ranking import RANKER_PARAMETERS
from .meta_evaluation.regression import PARAMETERS
from .meta_evaluation.training_time import predict_seconds
from .meta_features import FEATURE_COLUMNS, extract_meta_features
from .supervised_features import FISHER_COLUMNS, MI_COLUMNS, extract_supervised_features

QUALITY_COLUMNS = FEATURE_COLUMNS + MI_COLUMNS
RANK_COLUMNS = FEATURE_COLUMNS + FISHER_COLUMNS
UPLOAD_COLUMNS = QUALITY_COLUMNS + FISHER_COLUMNS
MAX_CLASSES = 50


def prepare(data, target, categorical, ignored=(), *, ids=None):
    """Hold out linked rows together and describe the remaining training partition."""
    # a row without an answer cannot be used for training or scoring.
    data = data.dropna(subset=[target]).reset_index(drop=True)
    y = data[target].astype(str)
    excluded = [target, *ignored] if ids is None else [target, *ignored, ids.name]
    X = data.drop(columns=excluded)
    if y.nunique() > MAX_CLASSES:
        raise ValueError(f"{target} has {y.nunique()} classes. Pick a target with at most {MAX_CLASSES}.")
    if X.empty or y.nunique() < 2:
        raise ValueError("Need at least one input feature and two target classes.")
    links = validation.groups(X, categorical, ids)
    if len(np.unique(links)) == len(X):
        train, test, _, _ = split_dataset(X, y)
    else:
        train, test = next(validation.group_folds(y, links, 5, SPLIT_SEED))
        if y.iloc[train].nunique() != y.nunique():
            raise ValueError("Training groups must contain every class.")
    check_matrix(X, train, categorical)
    X_train, y_train = X.iloc[train], y.iloc[train]
    validation.check_target(X_train, y_train)
    features = extract_meta_features(X_train, y_train, categorical_columns=categorical)
    supervised = extract_supervised_features(X_train, y_train, categorical_columns=categorical)
    features.update(supervised)
    return X, y, train.tolist(), test.tolist(), features


def _predict_candidates(model, rows, new, columns, **fit_options):
    train, test = preprocess(rows[columns], new[columns])
    identity = pd.get_dummies(rows.algorithm, dtype=float).reindex(columns=ALGORITHMS, fill_value=0)
    model.fit(np.column_stack((train, identity)), rows.macro_f1, **fit_options)
    return model.predict(np.column_stack((test, np.eye(len(ALGORITHMS))))).astype(float)


def rank_algorithms(features, table):
    """Rank complete queries with Fisher features and estimate card scores using MI."""
    rows = table.loc[table.status.eq("ok") & table.macro_f1.between(0, 1)].copy()
    new = pd.DataFrame([features] * len(ALGORITHMS))
    new["algorithm"] = ALGORITHMS

    # Each ranker query must contain all five classifiers in a contiguous block.
    rows["algorithm"] = pd.Categorical(rows.algorithm, categories=ALGORITHMS, ordered=True)
    rows = rows.sort_values(SPLIT + ["algorithm"])
    complete = rows.loc[rows.groupby(SPLIT).algorithm.transform("nunique").eq(len(ALGORITHMS))]
    groups = complete.groupby(SPLIT, sort=False).size().to_numpy()
    relevance = _predict_candidates(XGBRanker(**RANKER_PARAMETERS), complete, new, RANK_COLUMNS, group=groups)
    order = candidate_order(relevance)
    # Successful fits from incomplete tasks still inform the trade-off and card estimates.
    scores = _predict_candidates(XGBRegressor(**PARAMETERS), rows, new, QUALITY_COLUMNS)
    seconds = predict_seconds(table, new)
    return pd.DataFrame({"rank": range(1, len(order) + 1), "algorithm": np.array(ALGORITHMS)[order],
                         "predicted_macro_f1": scores[order].clip(0, 1),
                         "estimated_fit_seconds": seconds[order]})


def rerank(estimates, scores, order=None):
    # validation changes the ranking and scores, but the fit time estimates still apply.
    if order is None:
        order = candidate_order(scores)
    rows = estimates.set_index("algorithm").loc[np.array(ALGORITHMS)[order]].reset_index()
    rows["rank"] = np.arange(1, len(rows) + 1)
    rows["predicted_macro_f1"] = scores[order]
    return rows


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
    """List meta-features outside the range seen in training."""
    return [name for name in UPLOAD_COLUMNS
            if features[name] < table[name].min() or features[name] > table[name].max()]


def train_models(X, y, train, test, categorical, timeout):
    """Yield each candidate's outcome from the benchmark worker."""
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "data.pkl").write_bytes(pickle.dumps((X, y, train, test)))
        row = {"categorical_columns": json.dumps(categorical)}
        for name in ALGORITHMS:
            yield name, run_worker(folder, {"row": row, "algorithm": name, "config": {}}, timeout)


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
