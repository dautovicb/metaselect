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

def candidate_rows(plan, table):
    """Align all candidates to the plan and mask unusable scores."""

    # Check that results belong to the same benchmark batch.
    if "batch_id" in table and table["batch_id"].nunique(dropna=False) > 1:
        raise ValueError("Expected one benchmark batch")

    # Reject duplicate results and unknown algorithms.
    if table.duplicated(PAIR).any():
        raise ValueError("Duplicate candidate result")

    if not table["algorithm"].isin(ALGORITHMS).all():
        raise ValueError("Unknown algorithm")

    # Generate all expected dataset-algorithm combinations.
    candidates = pd.DataFrame({"algorithm": ALGORITHMS})
    expected = plan.merge(candidates, how="cross")

    # Match expected combinations with available results.
    rows = expected.merge(
        table,
        on=KEYS + ["algorithm"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (rows["_merge"] == "both").sum() != len(table):
        raise ValueError("Result does not match the inventory")

    # Validate scores and identify failure reasons.
    scores = pd.to_numeric(rows["macro_f1"], errors="coerce")

    reason = rows["status"].astype("string").fillna("missing_status")
    reason = reason.replace("", "missing_status")

    ok = reason == "ok"

    reason = reason.mask(
        ok & ~scores.between(0, 1).fillna(False),
        "invalid_score"
    )

    reason = reason.mask(
        ok & rows["macro_f1"].isna(),
        "missing_score"
    )

    reason = reason.mask(
        rows["_merge"] == "left_only",
        "missing_result"
    )

    rows["macro_f1"] = scores
    rows["reason"] = reason
    rows["valid"] = reason == "ok"

    # Record excluded candidates and their failure reasons.
    columns = KEYS + ["fold", "algorithm", "reason"]
    issues = rows.loc[~rows["valid"], columns].copy()

    rows.loc[~rows["valid"], "macro_f1"] = float("nan")
    rows = rows.drop(columns=["_merge", "reason", "valid"])
    return rows, issues.reset_index(drop=True)


def check_results(plan, table):
    """Keep complete five-way splits and report unusable candidates."""
    rows, issues = candidate_rows(plan, table)
    complete = rows.groupby(SPLIT)["macro_f1"].transform("count").eq(len(ALGORITHMS))
    return rows.loc[complete].reset_index(drop=True), issues
