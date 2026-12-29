"""Compare recommenders with and without landmark scores on the published folds."""

from io import BytesIO

import numpy as np
import pandas as pd

from ..benchmark import ALGORITHMS, ROOT
from ..benchmark.metadata import digest
from ..landmark_features import LANDMARK_COLUMNS
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import MI_COLUMNS
from . import validate_plan
from .folds import GROUP, KEYS, assign_folds, check_results
from .metrics import summarize
from .pairwise import evaluate as evaluate_pairwise
from .pairwise import winner_recall
from .regression import evaluate_regression
from .supervised import paired_gain

BASE_FEATURES = FEATURE_COLUMNS + MI_COLUMNS
VARIANTS = {"information": BASE_FEATURES, "information_landmarks": BASE_FEATURES + LANDMARK_COLUMNS}


def join_features(plan, table, information, landmarks):
    """Require one feature row per planned split, including rows with missing scores."""
    expected = plan[SPLIT].sort_values(SPLIT, ignore_index=True)
    for name, features, columns in (
        ("mutual information", information, MI_COLUMNS),
        ("landmark", landmarks, LANDMARK_COLUMNS),
    ):
        if not features[SPLIT].sort_values(SPLIT, ignore_index=True).equals(expected):
            raise ValueError(f"Expected one {name} feature row per planned split")
        table = table.merge(features[SPLIT + columns], on=SPLIT, validate="many_to_one")
    return table


def compare(plan, table, *, n_folds=5, expected_coverage=(160, 137)):
    """Keep each recommender's training policy and pair results on complete tasks."""
    validate_plan(plan, n_folds)
    complete, _ = check_results(plan, table)
    eligible = complete[KEYS + ["fold"]].drop_duplicates().sort_values(SPLIT, ignore_index=True)
    coverage = eligible.task_id.nunique(), eligible[GROUP].nunique()
    if coverage != expected_coverage:
        raise ValueError(f"Expected {expected_coverage} eligible tasks and families, found {coverage}")
    if not np.isfinite(complete[LANDMARK_COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError("No finite landmark scores on complete benchmark tasks")

    scores = complete.pivot(index=SPLIT, columns="algorithm", values="macro_f1")[list(ALGORITHMS)]
    tasks = complete.drop_duplicates(SPLIT).set_index(SPLIT, drop=False).loc[scores.index]
    evaluations = {}
    for variant, columns in VARIANTS.items():
        _, regression = evaluate_regression(plan, table, n_folds=n_folds, feature_columns=columns)
        evaluations["xgb_regressor", variant] = regression
        pairwise = evaluate_pairwise(tasks, scores, columns, weighted=True)
        evaluations["weighted_pairwise_rf", variant] = pairwise.assign(
            dataset_id=tasks.dataset_id
        ).reset_index(drop=True)

    summaries, recalls, per_split, losses = [], [], [], {}
    for (method, variant), result in evaluations.items():
        result = result.sort_values(SPLIT, ignore_index=True)
        if not result[KEYS + ["fold"]].equals(eligible):
            raise ValueError(f"Eligible splits or folds changed for {method} / {variant}")
        metrics = summarize(result).loc["group_macro", ["regret", "top1", "top3", "ndcg"]]
        summaries.append(dict(method=method, variant=variant, tasks=coverage[0],
                              families=coverage[1], **metrics))
        recommendations = result.set_index(SPLIT).recommendation.reindex(scores.index)
        recalls.extend(dict(method=method, variant=variant, **row)
                       for row in winner_recall(scores, recommendations))
        per_split.append(result.assign(method=method, variant=variant))
        task_regret = result.groupby([GROUP, "task_id"]).regret.mean()
        losses[method, variant] = task_regret.groupby(level=GROUP).mean()

    comparisons = []
    for method in ("xgb_regressor", "weighted_pairwise_rf"):
        gain, low, high = paired_gain(losses[method, "information"],
                                      losses[method, "information_landmarks"])
        comparisons.append(dict(method=method, baseline="information",
                                variant="information_landmarks", regret_saved=gain,
                                ci_low=low, ci_high=high))
    return dict(summary=pd.DataFrame(summaries), winner_recall=pd.DataFrame(recalls),
                comparisons=pd.DataFrame(comparisons), per_split=pd.concat(per_split, ignore_index=True))


def _load_benchmark(directory):
    try:
        return load_published_table(directory)
    except ValueError:
        # Git can check out the CSV with CRLF. Verify the canonical LF bytes.
        snapshot = (directory / "meta_dataset.csv").read_bytes()
        canonical = snapshot.replace(b"\r\n", b"\n")
        expected = (directory / "meta_dataset.sha256").read_text().strip()
        if canonical == snapshot or digest(canonical) != expected:
            raise
        return pd.read_csv(BytesIO(canonical))


def main():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    if not plan.equals(assign_folds(pd.read_csv(DATA_DIR / "benchmark_inventory.csv"))):
        raise ValueError("Published folds differ from the inventory")
    table = join_features(plan, _load_benchmark(DATA_DIR).drop(columns="batch_id"),
                          pd.read_csv(DATA_DIR / "supervised_features.csv"),
                          pd.read_csv(DATA_DIR / "landmark_features.csv"))
    reports = compare(plan, table)
    output = ROOT / "results/landmarking"
    output.mkdir(exist_ok=True)
    for name, report in reports.items():
        report.to_csv(output / f"{name}.csv", index=False)
    for name in ("summary", "comparisons", "winner_recall"):
        print(reports[name].to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
