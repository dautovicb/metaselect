"""Nested family-grouped grid search for the macro-F1 recommender."""
import argparse
from itertools import product

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..benchmark import ALGORITHMS, ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import MI_COLUMNS
from . import preprocess, validate_plan
from .folds import GROUP, KEYS, candidate_rows
from .metrics import split_metrics, summarize
from .pairwise import winner_recall
from .regression import PARAMETERS
from .supervised import paired_gain

GRID = dict(max_depth=[2, 3, 4, 5, 6], learning_rate=[0.01, 0.05, 0.1],
            min_child_weight=[1, 3, 5], reg_lambda=[1, 5, 10])
ROUNDS = (50, 100, 200, 400)
FIXED = dict(n_estimators=100, max_depth=3, learning_rate=0.05, min_child_weight=1, reg_lambda=1)
WIDTH = len(ALGORITHMS)
OUTPUT = ROOT / "results/tuning"


def benchmark():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    validate_plan(plan, 5)
    table = load_published_table(DATA_DIR).drop(columns="batch_id")
    info = pd.read_csv(DATA_DIR / "supervised_features.csv")
    if not info[SPLIT].sort_values(SPLIT, ignore_index=True).equals(plan[SPLIT]):
        raise ValueError("Expected one information row per split")
    rows, _ = candidate_rows(plan, table.merge(info[SPLIT + MI_COLUMNS], on=SPLIT, validate="many_to_one"))
    return rows


def matrices(rows, fold):
    """Fit preprocessing on measured training rows and retain five-row validation blocks."""
    test = rows.fold.eq(fold)
    train = ~test & rows.macro_f1.notna()
    x = rows[FEATURE_COLUMNS + MI_COLUMNS].replace([np.inf, -np.inf], np.nan)
    a, b = preprocess(x.loc[train], x.loc[test])
    identity = pd.get_dummies(rows.algorithm, dtype=float)[list(ALGORITHMS)]
    return (np.column_stack((a, identity.loc[train])), rows.loc[train, "macro_f1"].to_numpy(),
            np.column_stack((b, identity.loc[test])))


def targets(rows):
    """Weight complete tasks equally within each family. Pool RMSE over measured runs."""
    actual = rows.macro_f1.to_numpy()
    complete = np.isfinite(actual.reshape(-1, WIDTH)).all(axis=1)
    tasks = rows.iloc[::WIDTH].loc[complete]
    counts = tasks.groupby(GROUP).task_id.transform("size").to_numpy()
    weights = 1 / (counts * tasks[GROUP].nunique())
    return actual, complete, weights


def performance(target, predictions):
    actual, complete, weights = target
    scores = actual.reshape(-1, WIDTH)[complete]
    choices = predictions.reshape(-1, WIDTH)[complete].argmax(axis=1)
    regret = scores.max(axis=1) - scores[np.arange(len(scores)), choices]
    measured = np.isfinite(actual)
    rmse = np.sqrt(np.mean((predictions[measured] - actual[measured]) ** 2))
    return rmse, weights @ regret, weights @ (regret == 0)


def score_config(params, folds, target, rounds):
    # With fixed learning rate and no early stopping, shorter models are exact prefixes.
    predictions = np.empty((len(rounds), len(target[0])))
    for indices, (x, y, validation) in folds:
        model = XGBRegressor(**{**PARAMETERS, **params, "n_estimators": max(rounds)})
        model.fit(x, y)
        for i, n in enumerate(rounds):
            predictions[i, indices] = model.predict(validation, iteration_range=(0, n))
    records = []
    for n, estimates in zip(rounds, predictions, strict=True):
        rmse, regret, _ = performance(target, estimates)
        records.append(dict(**params, n_estimators=n, rmse=rmse, regret=regret))
    return records


def search(rows, jobs, grid=GRID, rounds=ROUNDS):
    """Each remaining outer fold serves once as the inner validation fold."""
    folds = [(rows.fold.eq(fold).to_numpy(), matrices(rows, fold)) for fold in sorted(rows.fold.unique())]
    target = targets(rows)
    batches = Parallel(n_jobs=jobs)(
        delayed(score_config)(dict(zip(grid, values, strict=True)), folds, target, rounds)
        for values in product(*grid.values())
    )
    return pd.DataFrame([record for batch in batches for record in batch])


def select(grid, objective):
    # Exact ties prefer fewer trees, then lower depth, then stable grid order.
    winner = grid.sort_values([objective, "n_estimators", "max_depth"], kind="stable").index[0]
    return {key: grid.at[winner, key].item() for key in FIXED}


def run_search(rows, jobs, output):
    output.mkdir(parents=True, exist_ok=True)
    grids = []
    for fold in sorted(rows.fold.unique()):
        scores = search(rows.loc[rows.fold.ne(fold)], jobs)
        grids.append(scores.assign(outer_fold=fold))
        print(f"Scored {len(scores)} configurations for outer fold {fold}", flush=True)
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(output / "inner_scores.csv", index=False)
    return grid


def learning_curve(x, y, validation, heldout, rounds=500):
    """Diagnostic only. No outer-fold outcome is used to select parameters."""
    target = targets(heldout)
    observed = np.isfinite(target[0])
    model = XGBRegressor(**{**PARAMETERS, "n_estimators": rounds}, eval_metric=["rmse", "mae"])
    model.fit(x, y, eval_set=[(x, y), (validation[observed], target[0][observed])], verbose=False)
    history = model.evals_result()
    curve = []
    for i in range(rounds):
        estimates = model.predict(validation, iteration_range=(0, i + 1))
        _, regret, top1 = performance(target, estimates)
        curve.append(dict(round=i + 1, regret=regret, top1=top1,
                          **{f"{name}_{metric}": history[key][metric][i]
                             for name, key in (("train", "validation_0"), ("heldout", "validation_1"))
                             for metric in ("rmse", "mae")}))
    return pd.DataFrame(curve)


def evaluate(rows, grid):
    predictions, selected, curves = [], [], []
    for fold, inner in grid.groupby("outer_fold"):
        x, y, validation = matrices(rows, fold)
        test = rows.loc[rows.fold.eq(fold)]
        curves.append(learning_curve(x, y, validation, test).assign(fold=fold))
        for method in ("fixed", "rmse", "regret"):
            params = FIXED if method == "fixed" else select(inner, method)
            model = XGBRegressor(**{**PARAMETERS, **params}).fit(x, y)
            selected.append(dict(fold=fold, method=method, **params))
            predictions.append(test[KEYS + ["fold", "algorithm", "macro_f1"]].assign(
                method=method, predicted_macro_f1=model.predict(validation)))
    return dict(predictions=pd.concat(predictions, ignore_index=True), selected=pd.DataFrame(selected),
                curves=pd.concat(curves, ignore_index=True))


def reports(predictions):
    summaries, recalls, splits, families = [], [], [], {}
    for method in ("fixed", "rmse", "regret"):
        rows = predictions.loc[predictions.method == method]
        scores = rows.pivot(index=SPLIT, columns="algorithm", values="macro_f1")[list(ALGORITHMS)].dropna()
        estimates = rows.pivot(index=SPLIT, columns="algorithm", values="predicted_macro_f1")
        estimates = estimates.loc[scores.index, list(ALGORITHMS)]
        metrics = [split_metrics(a, b) for a, b in zip(scores.to_numpy(), estimates.to_numpy(), strict=True)]
        tasks = rows.drop_duplicates(SPLIT).set_index(SPLIT).loc[scores.index, [GROUP, "fold"]]
        result = tasks.join(pd.DataFrame(metrics, index=scores.index))
        recall = list(winner_recall(scores, result.recommendation))
        recalls.extend(dict(method=method, **row) for row in recall)
        result = result.reset_index()
        splits.append(result.assign(method=method))
        families[method] = result.groupby(GROUP).regret.mean()
        saved, low, high = paired_gain(families["fixed"], families[method])
        errors = (rows.predicted_macro_f1 - rows.macro_f1).dropna()
        metrics = summarize(result).loc["group_macro", ["regret", "top1", "top3", "ndcg"]]
        summaries.append(dict(method=method, measured=len(errors), tasks=len(result),
                              families=len(families[method]), rmse=np.sqrt((errors**2).mean()),
                              mae=errors.abs().mean(), **metrics, regret_saved=saved, ci_low=low,
                              ci_high=high, macro_recall=np.mean([row["recall"] for row in recall]),
                              p95_regret=result.regret.quantile(.95), worst_regret=result.regret.max()))
    return dict(summary=pd.DataFrame(summaries), per_split=pd.concat(splits, ignore_index=True),
                winner_recall=pd.DataFrame(recalls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel grid workers")
    args = parser.parse_args()
    rows = benchmark()
    grid = run_search(rows, args.jobs, OUTPUT)
    results = evaluate(rows, grid)
    results.update(reports(results["predictions"]))
    for name, frame in results.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    print(results["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
