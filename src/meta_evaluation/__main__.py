"""Generate and inspect grouped evaluation folds."""

import pandas as pd

from ..benchmark import ROOT
from ..meta_dataset import DATA_DIR
from .folds import assign_folds


def main():

    # Load the audited benchmark inventory.
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv")

    # Generate five grouped folds.
    plan = assign_folds(inventory)

    # Create the output directory.
    output_dir = ROOT / "reports/meta-evaluation/full"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save reproducible fold assignments.
    plan.to_csv(output_dir / "folds.csv", index=False)

    # Display the evaluation summary.
    print("Total tasks:", len(plan))
    print("Total groups:", plan["dataset_group_id"].nunique())

    print("\nTasks per fold:")
    print(plan.groupby("fold").size())

    print("\nGroups per fold:")
    print(plan.groupby("fold")["dataset_group_id"].nunique())

    # Check whether any group appears in multiple folds.
    group_counts = plan.groupby("dataset_group_id")["fold"].nunique()

    print("\nGroups in multiple folds:", (group_counts > 1).sum())

    print("\nFold assignments saved to:", output_dir / "folds.csv")


if __name__ == "__main__":
    main()