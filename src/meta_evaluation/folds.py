"""Grouped fold assignments for meta-level evaluation."""

from numbers import Integral

import pandas as pd

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT

GROUP = "dataset_group_id"
KEYS = SPLIT + ["dataset_id", GROUP]
PAIR = SPLIT + ["algorithm"]

def assign_folds(inventory, n_folds=5):
    """Assign dataset groups to reproducible evaluation folds."""

    # Validate the requested number of folds.
    if not isinstance(n_folds, Integral) or n_folds < 2:
        raise ValueError("Need at least two folds")

    # Check dataset usability from the previous audit.
    if "usability_status" in inventory:
        usable = inventory["usability_status"].eq("usable").fillna(False)

        if not usable.all():
            raise ValueError("Check unusable inventory entries")

    # Keep only the columns needed for fold assignment.
    plan = inventory[KEYS].copy()

    if plan.isna().any().any() or plan[GROUP].astype(str).str.strip().eq("").any():
        raise ValueError("Missing split, dataset or group identity")

    if plan.duplicated(SPLIT).any():
        raise ValueError("Duplicate inventory split")

    if plan.groupby("dataset_id")[GROUP].nunique().max() > 1:
        raise ValueError("A dataset belongs to multiple groups")

    if plan.groupby("task_id")["dataset_id"].nunique().max() > 1:
        raise ValueError("A task refers to multiple datasets")

    # Count the number of splits in each dataset group.
    sizes = plan.groupby(GROUP, sort=True).size()

    if len(sizes) < n_folds:
        raise ValueError(
            f"Need {n_folds} distinct groups, found {len(sizes)}"
        )

    # Assign larger groups first.
    sizes = sizes.sort_values(ascending=False, kind="stable")

    loads = [0] * n_folds
    mapping = {}

    # Assign each group to the least populated fold.
    for group, size in sizes.items():
        index = loads.index(min(loads))

        mapping[group] = index + 1
        loads[index] += size

    plan["fold"] = plan[GROUP].map(mapping)

    return plan.sort_values(SPLIT, ignore_index=True)