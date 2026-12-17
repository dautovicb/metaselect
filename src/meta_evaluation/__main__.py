"""Generate grouped evaluation folds and coverage reports."""

import pandas as pd

from ..benchmark import ROOT
from ..meta_dataset import DATA_DIR, SPLIT
from .folds import assign_folds, check_results


def main():

    # Load the benchmark inventory and meta-dataset.
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv")
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")

    # Generate five grouped folds.
    plan = assign_folds(inventory)

    # Create the output directory.
    output_dir = ROOT / "reports/meta-evaluation/full"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save reproducible fold assignments.
    plan.to_csv(output_dir / "folds.csv", index=False)

    # Validate candidate results.
    valid_rows, issues = check_results(plan, table)

    # Save missing and failed candidate results.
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


if __name__ == "__main__":
    main()