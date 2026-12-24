import json

import pandas as pd

from . import ROOT
from ..datasets.audit import (
    audit_class_distribution,
    validate_partitions,
    audit_feature_types,
    assess_task_usability
)
from ..datasets.groups import assign_dataset_groups

DATA_DIR = ROOT / "data" / "processed"


def load_collection_data(directory=DATA_DIR):
    """Load the existing benchmark collection outputs."""

    summary = pd.read_csv(directory / "dataset_summary.csv")

    failures = pd.read_csv(directory / "failed_datasets.csv")

    meta_features = pd.read_csv(directory / "meta_features.csv")

    with open(directory / "run_metadata.json", encoding="utf-8") as file:
        metadata = json.load(file)

    return summary, failures, meta_features, metadata


def build_inventory(summary, failures, metadata):
    """Create an inventory containing every benchmark suite task."""

    inventory = pd.DataFrame({
        "task_id": metadata["suite_task_ids"]
    })

    inventory = inventory.merge(
        summary,
        on="task_id",
        how="left",
        validate="one_to_one"
    )

    successful_ids = set(summary["task_id"])
    failed_ids = set(failures["task_id"].dropna())

    inventory["collection_status"] = "not_attempted"

    inventory.loc[
        inventory["task_id"].isin(successful_ids),
        "collection_status"
    ] = "collected"

    inventory.loc[
        inventory["task_id"].isin(failed_ids),
        "collection_status"
    ] = "failed"

    failure_reasons = failures.dropna(subset=["task_id"]).set_index(
        "task_id"
    )["reason"]

    inventory["failure_reason"] = inventory["task_id"].map(
        failure_reasons
    ).astype("string").fillna("")

    return inventory


def audit_collection(directory):
    summary, failures, meta_features, metadata = load_collection_data(directory)

    inventory = build_inventory(summary, failures, metadata)

    inventory = audit_class_distribution(inventory, meta_features)

    inventory = validate_partitions(inventory, directory)

    inventory = audit_feature_types(inventory, meta_features)

    inventory = assign_dataset_groups(inventory, tabzilla=metadata.get("source") == "tabzilla")

    return assess_task_usability(inventory)


def main():
    inventory = audit_collection(DATA_DIR)

    print("Total suite tasks:", len(inventory))

    print("\nCollection status:")
    print(inventory["collection_status"].value_counts())

    print("\nClass imbalance:")
    print(inventory["class_imbalance_flag"].value_counts())

    print("\nHighly imbalanced datasets:")
    print(
        inventory.loc[
            inventory["class_imbalance_flag"] == "high",
            ["dataset_name", "imbalance_ratio"]
        ].to_string(index=False)
    )

    print("\nPartition validity:")
    print(inventory["partition_status"].value_counts())

    print("\nInvalid partitions:")
    print(
        inventory.loc[
            inventory["partition_status"] == "invalid",
            ["dataset_name", "partition_issues"]
        ].to_string(index=False)
    )

    print("\nFeature types:")
    print(inventory["feature_type"].value_counts())

    print("\nFeature type audit:")
    print(inventory["feature_type_flag"].value_counts())

    print("\nCategorical declarations:")
    print(inventory["categorical_declaration_status"].value_counts())

    print("\nFlagged feature types:")
    print(
        inventory.loc[
            inventory["feature_type_flag"] == "flagged",
            ["dataset_name", "feature_type_issues"]
        ].to_string(index=False)
    )

    print("\nDataset groups:")
    print(inventory["dataset_group_id"].value_counts())

    print("\nTotal dataset groups:")
    print(inventory["dataset_group_id"].nunique())

    print("\nShared dataset groups:")

    group_counts = inventory["dataset_group_id"].value_counts()

    print(group_counts[group_counts > 1])

    print("\nTask usability:")
    print(inventory["usability_status"].value_counts())

    usable = inventory[
        inventory["usability_status"] == "usable"
    ]

    print("\nTotal usable tasks:", len(usable))

    print(
        "Total usable evaluation groups:",
        usable["dataset_group_id"].nunique()
    )

    print("\nExcluded tasks:")
    print(
        inventory.loc[
            inventory["usability_status"] == "excluded",
            ["dataset_name", "exclusion_reason"]
        ].to_string(index=False)
    )

    inventory.to_csv(
        DATA_DIR / "benchmark_inventory.csv",
        index=False
    )


if __name__ == "__main__":
    main()
