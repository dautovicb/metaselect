"""Nested family-grouped grid search for the macro-F1 recommender."""
import argparse
from itertools import product

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from xgboost import XGBRanker, XGBRegressor

from ..benchmark import ALGORITHMS, ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import FISHER_COLUMNS, MI_COLUMNS
from . import preprocess, validate_plan
from .folds import GROUP, KEYS, candidate_rows
from .metrics import split_metrics, summarize
from .pairwise import winner_recall
from .ranking import RANKER_PARAMETERS
from .regression import PARAMETERS
from .supervised import paired_gain

GRID = dict(max_depth=[2, 3, 4, 5, 6], learning_rate=[0.01, 0.05, 0.1],
            min_child_weight=[1, 3, 5], reg_lambda=[1, 5, 10])
ROUNDS = (50, 100, 200, 400)
FIXED = dict(n_estimators=100, max_depth=3, learning_rate=0.05, min_child_weight=1, reg_lambda=1)
WIDTH = len(ALGORITHMS)
OUTPUT = ROOT / "results/tuning"
FISHER_OUTPUT = ROOT / "results/fisher_tuning"
FISHER_METHODS = ("fixed", "rmse", "regret", "top1", "top3", "macro_recall")
RANKER_OUTPUT = ROOT / "results/ranker_tuning"
RANKER_METHODS = ("fixed", "top1", "regret", "macro_recall")
REGRESSOR_METHODS = ("fixed", "rmse", "regret")


def methods(ranking, fisher):
    if ranking:
        return RANKER_METHODS
    return FISHER_METHODS if fisher else REGRESSOR_METHODS


def benchmark(*, ranking=False, fisher=False):
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    validate_plan(plan, 5)
    table = load_published_table(DATA_DIR).drop(columns="batch_id")
    info = pd.read_csv(DATA_DIR / "supervised_features.csv")
    if not info[SPLIT].sort_values(SPLIT, ignore_index=True).equals(plan[SPLIT]):
        raise ValueError("Expected one supervised feature row per split")
    columns = FISHER_COLUMNS if ranking or fisher else MI_COLUMNS
    rows, _ = candidate_rows(plan, table.merge(info[SPLIT + columns], on=SPLIT, validate="many_to_one"))
    if ranking:
        rows = rows.loc[rows.groupby(SPLIT).macro_f1.transform("count").eq(WIDTH)]
        if not np.all(rows.algorithm.to_numpy().reshape(-1, WIDTH) == np.array(ALGORITHMS)):
            raise ValueError("Expected complete queries in benchmark order")
    return rows


def matrices(rows, fold, *, ranking=False, fisher=False):
    """Fit preprocessing on measured training rows and retain five-row validation blocks."""
    test = rows.fold.eq(fold)
    train = ~test & rows.macro_f1.notna()
    columns = FISHER_COLUMNS if ranking or fisher else MI_COLUMNS
    x = rows[FEATURE_COLUMNS + columns].replace([np.inf, -np.inf], np.nan)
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


def selection_metrics(target, predictions):
    actual, complete, weights = target
    scores = actual.reshape(-1, WIDTH)[complete]
    choices = predictions.reshape(-1, WIDTH)[complete].argmax(axis=1)
    regret = scores.max(axis=1) - scores[np.arange(len(scores)), choices]
    return scores, choices, weights @ regret, weights @ (regret == 0)


def performance(target, predictions, *, ranking=False):
    scores, choices, regret, top1 = selection_metrics(target, predictions)
    if ranking:
        winners = scores == scores.max(axis=1, keepdims=True)
        unique = winners.sum(axis=1) == 1
        best = scores[unique].argmax(axis=1)
        counts = np.bincount(best, minlength=WIDTH)
        if not counts.all():
            raise ValueError("Each classifier needs a unique win to evaluate macro recall")
        hits = np.bincount(best[choices[unique] == best], minlength=WIDTH)
        return np.mean(hits / counts), regret, top1
    actual = target[0]
    measured = np.isfinite(actual)
    rmse = np.sqrt(np.mean((predictions[measured] - actual[measured]) ** 2))
    return rmse, regret, top1


def fit_model(x, y, params, *, ranking):
    if ranking:
        model = XGBRanker(**{**RANKER_PARAMETERS, **params})
        return model.fit(x, y, group=np.full(len(y) // WIDTH, WIDTH))
    return XGBRegressor(**{**PARAMETERS, **params}).fit(x, y)


def top_three(target, predictions):
    actual, complete, weights = target
    scores = actual.reshape(-1, WIDTH)[complete]
    estimates = predictions.reshape(-1, WIDTH)[complete]
    order = np.argsort(-estimates, axis=1, kind="stable")[:, :3]
    selected = np.take_along_axis(scores, order, axis=1)
    return weights @ (selected.max(axis=1) == scores.max(axis=1))


def score_config(params, folds, target, rounds, ranking, fisher):
    # With fixed learning rate and no early stopping, shorter models are exact prefixes.
    predictions = np.empty((len(rounds), len(target[0])))
    for indices, (x, y, validation) in folds:
        model = fit_model(x, y, dict(params, n_estimators=max(rounds)), ranking=ranking)
        for i, n in enumerate(rounds):
            predictions[i, indices] = model.predict(validation, iteration_range=(0, n))
    records = []
    for n, estimates in zip(rounds, predictions, strict=True):
        value, regret, top1 = performance(target, estimates, ranking=ranking)
        metrics = dict(macro_recall=value, top1=top1) if ranking else dict(rmse=value)
        if fisher:
            recall, _, _ = performance(target, estimates, ranking=True)
            metrics.update(top1=top1, top3=top_three(target, estimates), macro_recall=recall)
        records.append(dict(**params, n_estimators=n, **metrics, regret=regret))
    return records


def search(rows, jobs, grid=GRID, rounds=ROUNDS, *, ranking=False, fisher=False):
    """Each remaining outer fold serves once as the inner validation fold."""
    folds = [(rows.fold.eq(fold).to_numpy(), matrices(rows, fold, ranking=ranking, fisher=fisher))
             for fold in sorted(rows.fold.unique())]
    target = targets(rows)
    batches = Parallel(n_jobs=jobs)(
        delayed(score_config)(dict(zip(grid, values, strict=True)), folds, target, rounds, ranking, fisher)
        for values in product(*grid.values())
    )
    return pd.DataFrame([record for batch in batches for record in batch])


def select(grid, objective):
    # Exact ties prefer fewer trees, then lower depth, then stable grid order.
    minimize = objective in ("rmse", "regret")
    winner = grid.sort_values([objective, "n_estimators", "max_depth"],
                              ascending=[minimize, True, True], kind="stable").index[0]
    return {key: grid.at[winner, key].item() for key in FIXED}


def run_search(rows, jobs, output, *, ranking=False, fisher=False):
    output.mkdir(parents=True, exist_ok=True)
    grids = []
    for fold in sorted(rows.fold.unique()):
        scores = search(rows.loc[rows.fold.ne(fold)], jobs, ranking=ranking, fisher=fisher)
        grids.append(scores.assign(outer_fold=fold))
        print(f"Scored {len(scores)} configurations for outer fold {fold}", flush=True)
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(output / "inner_scores.csv", index=False)
    return grid


def learning_curve(x, y, validation, heldout, rounds=500, *, fisher=False):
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
        if fisher:
            curve[-1]["top3"] = top_three(target, estimates)
    return pd.DataFrame(curve)


def ranker_curve(x, y, validation, training, heldout, rounds=500):
    """Track recommendation quality without interpreting ranking scores as F1."""
    model = fit_model(x, y, {"n_estimators": rounds}, ranking=True)
    curve = pd.DataFrame({"round": range(1, rounds + 1)})
    for name, rows, inputs in (("train", training, x), ("heldout", heldout, validation)):
        target = targets(rows)
        scores = [selection_metrics(target, model.predict(inputs, iteration_range=(0, n)))[2:]
                  for n in curve["round"]]
        curve[[f"{name}_{metric}" for metric in ("regret", "top1")]] = scores
    return curve


def evaluate(rows, grid, *, ranking=False, fisher=False):
    predictions, selected, curves = [], [], []
    for fold, inner in grid.groupby("outer_fold"):
        x, y, validation = matrices(rows, fold, ranking=ranking, fisher=fisher)
        test = rows.loc[rows.fold.eq(fold)]
        if ranking:
            curve = ranker_curve(x, y, validation, rows.loc[rows.fold.ne(fold)], test)
        else:
            curve = learning_curve(x, y, validation, test, fisher=fisher)
        curves.append(curve.assign(fold=fold))
        for method in methods(ranking, fisher):
            params = FIXED if method == "fixed" else select(inner, method)
            model = fit_model(x, y, params, ranking=ranking)
            selected.append(dict(fold=fold, method=method, **params))
            column = "ranking_score" if ranking else "predicted_macro_f1"
            predictions.append(test[KEYS + ["fold", "algorithm", "macro_f1"]].assign(
                method=method, **{column: model.predict(validation)}))
    return dict(predictions=pd.concat(predictions, ignore_index=True), selected=pd.DataFrame(selected),
                curves=pd.concat(curves, ignore_index=True))


def reports(predictions, *, ranking=False, fisher=False):
    summaries, recalls, splits, families = [], [], [], {}
    for method in methods(ranking, fisher):
        rows = predictions.loc[predictions.method == method]
        scores = rows.pivot(index=SPLIT, columns="algorithm", values="macro_f1")[list(ALGORITHMS)].dropna()
        column = "ranking_score" if ranking else "predicted_macro_f1"
        estimates = rows.pivot(index=SPLIT, columns="algorithm", values=column)
        estimates = estimates.loc[scores.index, list(ALGORITHMS)]
        metrics = [split_metrics(a, b, predict_scores=not ranking)
                   for a, b in zip(scores.to_numpy(), estimates.to_numpy(), strict=True)]
        tasks = rows.drop_duplicates(SPLIT).set_index(SPLIT).loc[scores.index, [GROUP, "fold"]]
        result = tasks.join(pd.DataFrame(metrics, index=scores.index))
        recall = list(winner_recall(scores, result.recommendation))
        recalls.extend(dict(method=method, **row) for row in recall)
        result = result.reset_index()
        splits.append(result.assign(method=method))
        families[method] = result.groupby(GROUP).regret.mean()
        saved, low, high = paired_gain(families["fixed"], families[method])
        errors = {}
        if not ranking:
            residuals = (rows.predicted_macro_f1 - rows.macro_f1).dropna()
            errors = dict(rmse=np.sqrt((residuals**2).mean()), mae=residuals.abs().mean())
        metrics = summarize(result).loc["group_macro", ["regret", "top1", "top3", "ndcg"]]
        summaries.append(dict(method=method, measured=rows.macro_f1.count(), tasks=len(result),
                              families=len(families[method]), **errors, **metrics, regret_saved=saved, ci_low=low,
                              ci_high=high, macro_recall=np.mean([row["recall"] for row in recall]),
                              p95_regret=result.regret.quantile(.95), worst_regret=result.regret.max()))
    return dict(summary=pd.DataFrame(summaries), per_split=pd.concat(splits, ignore_index=True),
                winner_recall=pd.DataFrame(recalls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel grid workers")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--fisher", action="store_true", help="Tune XGBRegressor with Fisher features")
    experiment.add_argument("--ranker", action="store_true", help="Tune XGBRanker with Fisher features")
    args = parser.parse_args()
    output = RANKER_OUTPUT if args.ranker else FISHER_OUTPUT if args.fisher else OUTPUT
    options = dict(ranking=args.ranker, fisher=args.fisher)
    rows = benchmark(**options)
    grid = run_search(rows, args.jobs, output, **options)
    results = evaluate(rows, grid, **options)
    results.update(reports(results["predictions"], **options))
    if args.fisher:
        from .shortlists import compare_shortlists
        results.update(compare_shortlists(rows, results["predictions"]))
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(results["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
