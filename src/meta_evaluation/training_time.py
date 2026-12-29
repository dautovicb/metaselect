"""Estimate pipeline fit seconds from training descriptors and classifier identity."""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..benchmark import ALGORITHMS, ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from . import preprocess, validate_plan
from .folds import KEYS, candidate_rows
from .regression import PARAMETERS


def measured(rows):
    seconds = rows["fit_seconds"]
    return rows.loc[rows["status"].eq("ok") & np.isfinite(seconds) & seconds.gt(0)]


def predict_seconds(history, candidates):
    """Predict typical fit times on the benchmark hardware, in candidate order."""
    train = measured(history)
    if train.empty:
        raise ValueError("No successful positive training times")

    def identity(rows):
        return pd.get_dummies(rows["algorithm"], dtype=float).reindex(columns=ALGORITHMS, fill_value=0)

    x_train, x_test = preprocess(train[FEATURE_COLUMNS], candidates[FEATURE_COLUMNS])
    model = XGBRegressor(**PARAMETERS)
    model.fit(np.column_stack((x_train, identity(train))), np.log(train["fit_seconds"]))
    return np.exp(model.predict(np.column_stack((x_test, identity(candidates)))).astype(float))


def time_savings(seconds, reference=None):
    """Return the reference seconds and percent less time, indexed by algorithm."""
    times = seconds.where(np.isfinite(seconds) & seconds.gt(0))
    if reference is None:
        baseline = times.reindex(ALGORITHMS).sum(min_count=len(ALGORITHMS))
    else:
        baseline = times.get(reference, np.nan)
    return baseline, 100 * (1 - times / baseline)


def evaluate(plan, table, n_folds=5):
    validate_plan(plan, n_folds)
    rows, _ = candidate_rows(plan, table)
    rows = measured(rows).copy()
    for fold in range(1, n_folds + 1):
        test = rows["fold"].eq(fold)
        train = rows.loc[~test]
        rows.loc[test, "predicted_seconds"] = predict_seconds(train, rows.loc[test])
        medians = train.groupby("algorithm")["fit_seconds"].median()
        rows.loc[test, "median_seconds"] = rows.loc[test, "algorithm"].map(medians)
    results = rows[KEYS + ["fold", "algorithm", "fit_seconds", "predicted_seconds", "median_seconds"]]
    # Only complete tasks have a measured reference for fitting all five.
    complete = results.groupby(SPLIT)["algorithm"].transform("size").eq(len(ALGORITHMS))
    full = results.loc[complete]
    summary = []
    for column in ("predicted_seconds", "median_seconds"):
        ratio = results[column] / results["fit_seconds"]
        factor = np.maximum(ratio, 1 / ratio)
        shares = full[["fit_seconds", column]] / full.groupby(SPLIT)[["fit_seconds", column]].transform("sum")
        summary.append(dict(method=column, runs=len(results), complete_tasks=full.groupby(SPLIT).ngroups,
                            median_error_factor=factor.median(), within_factor_two=factor.le(2).mean(),
                            mae_seconds=(results[column] - results["fit_seconds"]).abs().mean(),
                            savings_mae_pp=100 * (shares[column] - shares["fit_seconds"]).abs().mean()))
    return results, pd.DataFrame(summary)


def main():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    table = load_published_table(DATA_DIR).drop(columns="batch_id")
    results, summary = evaluate(plan, table)
    output = ROOT / "results/training_time"
    output.mkdir(exist_ok=True)
    results.to_csv(output / "predictions.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
