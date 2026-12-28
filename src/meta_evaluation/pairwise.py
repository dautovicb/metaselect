"""Compare pairwise random forests and fixed portfolios on the saved folds."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..benchmark import ALGORITHMS, ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import MI_COLUMNS
from . import preprocess, validate_plan
from .folds import check_results
from .metrics import split_metrics, summarize
from .portfolios import portfolios
from .regression import evaluate_regression
from .supervised import paired_gain

FEATURE_SETS = {
    "size": ["n_samples", "n_features"],
    "baseline": FEATURE_COLUMNS,
    "information": FEATURE_COLUMNS + MI_COLUMNS,
}


def pairwise_votes(train, scores, test, weighted):
    """Each pair casts one vote. Ignore exact training ties."""
    votes = np.zeros((len(test), len(ALGORITHMS)))
    for left, right in combinations(range(len(ALGORITHMS)), 2):
        difference = scores[:, left] - scores[:, right]
        decisive = difference != 0
        if not decisive.any():
            votes[:, [left, right]] += 0.5
            continue
        margin = difference[decisive]
        model = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
        model.fit(train[decisive], margin > 0, sample_weight=abs(margin) if weighted else None)
        prefer_left = model.predict(test)
        votes[:, left] += prefer_left
        votes[:, right] += ~prefer_left
    return votes


def evaluate(tasks, scores, columns, weighted):
    votes = np.zeros(scores.shape)
    for fold in sorted(tasks.fold.unique()):
        test = tasks.fold.eq(fold)
        train_x, test_x = preprocess(tasks.loc[~test, columns], tasks.loc[test, columns])
        votes[test] = pairwise_votes(train_x, scores.loc[~test].to_numpy(), test_x, weighted)

    results = tasks[SPLIT + ["dataset_group_id", "fold"]].copy()
    metrics = [split_metrics(actual, predicted, predict_scores=False)
               for actual, predicted in zip(scores.to_numpy(), votes, strict=True)]
    return results.join(pd.DataFrame(metrics, index=tasks.index))


def winner_recall(scores, recommendations):
    """Count a unique win only when one classifier strictly beats all others."""
    winners = scores.eq(scores.max(axis=1), axis=0)
    unique = winners.sum(axis=1).eq(1)
    for name in ALGORITHMS:
        won = unique & winners[name]
        selected = recommendations.eq(name)
        yield dict(algorithm=name, recommended=int(selected.sum()), unique_wins=int(won.sum()),
                   recovered=int(selected[won].sum()), recall=selected[won].mean())


def main():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    validate_plan(plan, 5)
    table = load_published_table(DATA_DIR).drop(columns="batch_id")
    features = pd.read_csv(DATA_DIR / "supervised_features.csv")
    if not features[SPLIT].sort_values(SPLIT, ignore_index=True).equals(plan[SPLIT]):
        raise ValueError("Expected one feature row per split")
    table = table.merge(features[SPLIT + MI_COLUMNS], on=SPLIT, validate="many_to_one")
    rows, _ = check_results(plan, table)
    tasks = rows.drop_duplicates(SPLIT).set_index(SPLIT, drop=False)
    scores = rows.pivot(index=SPLIT, columns="algorithm", values="macro_f1")
    scores = scores.loc[tasks.index, list(ALGORITHMS)]
    subsets, choices, coverage = portfolios(scores, tasks.fold, tasks.dataset_group_id)
    sbs = subsets.loc[subsets["size"] == 1, "regret"].min()
    cv_sbs = coverage.loc[coverage["size"] == 1, "oracle_regret"].iloc[0]

    # Reproduce the strongest previous regressor, including partial training tasks.
    _, reference = evaluate_regression(plan, table, feature_columns=FEATURE_SETS["information"])
    reference = reference.drop(columns=["mae", "rmse", "dataset_id"])
    methods = {"regressor_information": reference.set_index(SPLIT, drop=False).loc[tasks.index]}
    for name, columns in FEATURE_SETS.items():
        for weighted in (False, True):
            method = ("weighted_" if weighted else "unweighted_") + name
            print("Evaluating", method, flush=True)
            methods[method] = evaluate(tasks, scores, columns, weighted)

    summaries, recalls, comparisons = [], [], []
    losses = {name: result.groupby("dataset_group_id").regret.mean() for name, result in methods.items()}
    for name, result in methods.items():
        metrics = summarize(result.reset_index(drop=True)).loc["group_macro", ["regret", "top1", "top3", "ndcg"]]
        summaries.append(dict(method=name, **metrics, gap_closed=1 - metrics.regret / sbs,
                              cv_gap_closed=1 - metrics.regret / cv_sbs))
        recalls.extend(dict(method=name, **row) for row in winner_recall(scores, result.recommendation))
        if name.startswith("weighted_"):
            for baseline in (name.replace("weighted_", "unweighted_"), "regressor_information"):
                gain, low, high = paired_gain(losses[baseline], losses[name])
                comparisons.append(dict(method=name, baseline=baseline, regret_saved=gain,
                                        ci_low=low, ci_high=high))

    output = ROOT / "results/pairwise"
    output.mkdir(exist_ok=True)
    reports = {"summary": pd.DataFrame(summaries), "comparisons": pd.DataFrame(comparisons),
               "winner_recall": pd.DataFrame(recalls), "portfolios": subsets,
               "fold_choices": choices, "coverage": coverage,
               "per_split": pd.concat(methods, names=["method"]).reset_index(level=0)}
    for name, report in reports.items():
        report.to_csv(output / f"{name}.csv", index=False)
    print(reports["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
