"""Compare information and Fisher descriptors on the frozen folds."""
import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from ..benchmark import ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import MI_COLUMNS, FISHER_COLUMNS, benchmark_features
from .folds import assign_folds
from .metrics import summarize
from .ranking import evaluate_ranking
from .regression import evaluate_regression, score_errors

VARIANTS = {"baseline": [], "information": MI_COLUMNS, "fisher": FISHER_COLUMNS,
            "both": MI_COLUMNS + FISHER_COLUMNS}


def paired_gain(reference, regret):
    if not reference.index.equals(regret.index):
        raise ValueError("Expected the same evaluated dataset families")
    gain = (reference - regret).to_numpy()
    draws = np.random.default_rng(42).choice(gain, (5000, len(gain))).mean(axis=1)
    return gain.mean(), *np.percentile(draws, [2.5, 97.5])


def compare(plan, table, most_frequent):
    rows = []
    for method, evaluate in [("xgb_ranker", evaluate_ranking), ("xgb_regressor", evaluate_regression)]:
        for variant, extra in VARIANTS.items():
            predictions, results = evaluate(plan, table, feature_columns=FEATURE_COLUMNS + extra)
            metrics = summarize(results).loc["group_macro", ["regret", "top1", "top3", "ndcg"]]
            regret = results.groupby("dataset_group_id").regret.mean()
            if variant == "baseline":
                baseline = regret
            saved, low, high = paired_gain(baseline, regret)
            mf_saved, mf_low, mf_high = paired_gain(most_frequent, regret)
            row = dict(method=method, variant=variant, **metrics,
                       regret_saved=saved, ci_low=low, ci_high=high,
                       saved_vs_most_frequent=mf_saved, mf_ci_low=mf_low, mf_ci_high=mf_high)
            if method == "xgb_regressor":
                row["pooled_mae"] = score_errors(predictions)["mae"]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Recompute from OpenML training splits")
    parser.add_argument("--table", type=Path, help="Meta-dataset from a new benchmark batch")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/openml")
    args = parser.parse_args()

    if args.table:
        table = pd.read_csv(args.table)
        if table.batch_id.nunique(dropna=False) != 1:
            parser.error("Expected one benchmark batch")
        results = args.table.parent / "results"
    else:
        table = load_published_table(DATA_DIR).drop(columns="batch_id")
        results = ROOT / "results"

    base = results / "baseline"
    output = results / "supervised"
    plan = pd.read_csv(base / "folds.csv")
    if not plan.equals(assign_folds(pd.read_csv(DATA_DIR / "benchmark_inventory.csv"))):
        parser.error("Published folds differ from the inventory")

    path = DATA_DIR / "supervised_features.csv"
    if args.extract:
        extracted = pd.DataFrame(benchmark_features(DATA_DIR, args.cache_dir))
        snapshot_csv = extracted.to_csv(index=False)
        features = pd.read_csv(StringIO(snapshot_csv))
    else:
        features = pd.read_csv(path)
    if not features[SPLIT].sort_values(SPLIT, ignore_index=True).equals(plan[SPLIT]):
        parser.error("Expected one feature row per split")
    table = table.merge(features[SPLIT + MI_COLUMNS + FISHER_COLUMNS], on=SPLIT, validate="many_to_one")
    published = pd.read_csv(base / "per_split.csv")
    most_frequent = published.loc[published.method == "most_frequent"]
    summary = compare(plan, table, most_frequent.groupby("dataset_group_id").regret.mean())
    output.mkdir(exist_ok=True)
    if args.extract:
        if args.table:
            path = args.table.parent / "supervised_features.csv"
        path.write_text(snapshot_csv)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
