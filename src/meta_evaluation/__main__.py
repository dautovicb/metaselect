"""Generate grouped evaluation folds and coverage reports."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor

from ..benchmark import ROOT
from ..meta_dataset import DATA_DIR, SPLIT, PILOT_TASKS
from .folds import assign_folds, check_results
from . import evaluate
from .metrics import summarize


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Use the ten pilot tasks"
    )

    parser.add_argument(
        "--table",
        type=Path,
        default=DATA_DIR / "meta_dataset.csv"
    )

    args = parser.parse_args()

    # Load the benchmark inventory and meta-dataset.
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv")
    table = pd.read_csv(args.table)

    # Keep pilot assignments separate from the full benchmark.
    scope = "full"

    if args.pilot:
        scope = "pilot"

        inventory = inventory[
            inventory["task_id"].isin(PILOT_TASKS)
        ]

        table = table[
            table["task_id"].isin(PILOT_TASKS)
        ]

        if set(inventory["task_id"]) != set(PILOT_TASKS):
            parser.error("Pilot tasks missing from inventory")

    # Generate five grouped folds.
    plan = assign_folds(inventory)

    # Create the output directory.
    output_dir = ROOT / "reports/meta-evaluation" / scope
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate candidate results.
    valid_rows, issues = check_results(plan, table)

    # Invalidate previous metrics before publishing new coverage, even if
    # this run skips evaluation or fails during model fitting.
    for name in ("per_split.csv", "summary.csv"):
        (output_dir / name).unlink(missing_ok=True)

    plan.to_csv(output_dir / "folds.csv", index=False)
    issues.to_csv(output_dir / "exclusions.csv", index=False)

    # Count tasks and groups in each fold.
    coverage = plan.groupby("fold").agg(
        splits=("task_id", "size"),
        groups=("dataset_group_id", "nunique")
    )

    # Count complete splits only once.
    complete = valid_rows.drop_duplicates(SPLIT)

    coverage["complete"] = (
        complete.groupby("fold").size()
        .reindex(coverage.index, fill_value=0)
    )

    # Calculate the number of excluded splits.
    coverage["excluded"] = (
        coverage["splits"] - coverage["complete"]
    )

    # Save the coverage report.
    coverage.to_csv(output_dir / "coverage.csv")

    # Display the evaluation summary.
    print("Evaluation scope:", scope)
    print("Total tasks:", len(plan))
    print("Total groups:", plan["dataset_group_id"].nunique())

    print("\nEvaluation coverage:")
    print(coverage)

    print("\nComplete splits:", len(complete))
    print("Excluded splits:", len(plan) - len(complete))

    # Check whether any group appears in multiple folds.
    group_counts = plan.groupby("dataset_group_id")["fold"].nunique()

    print("\nGroups in multiple folds:", (group_counts > 1).sum())

    # Display failure reasons by algorithm.
    if not issues.empty:
        print("\nExclusions by algorithm and reason:")
        print(pd.crosstab(issues["algorithm"], issues["reason"]))

    print("\nReports saved to:", output_dir)

    # Skip evaluation if a test fold has no complete splits.
    empty = coverage.index[
        coverage["complete"] == 0
    ].tolist()

    if empty:
        print("Evaluation skipped. Empty test folds:", empty)
        return

    # Predict each algorithm's mean score on the training folds.
    results, _ = evaluate(plan, table, DummyRegressor)

    summary = summarize(results)

    # Save individual and aggregated evaluation results.
    results.to_csv(output_dir / "per_split.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")

    print("\nEvaluation results (training mean per algorithm):")
    print(summary.to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
