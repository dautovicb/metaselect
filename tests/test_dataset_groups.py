import pandas as pd

from src.datasets.groups import (
    DATASET_GROUPS,
    assign_dataset_groups
)


def test_mfeat_datasets_share_group():
    inventory = pd.DataFrame({
        "dataset_id": [12, 14, 16, 18, 22, 40979],
        "collection_status": ["collected"] * 6
    })

    result = assign_dataset_groups(inventory)

    assert result["dataset_group_id"].nunique() == 1

    assert result["dataset_group_id"].iloc[0] == (
        "uci_multiple_features"
    )


def test_unrelated_datasets_have_separate_groups():
    inventory = pd.DataFrame({
        "dataset_id": [3, 6, 11],
        "collection_status": ["collected"] * 3
    })

    result = assign_dataset_groups(inventory)

    assert result["dataset_group_id"].tolist() == [
        "openml_3",
        "openml_6",
        "openml_11"
    ]


def test_same_dataset_shares_group():
    inventory = pd.DataFrame({
        "dataset_id": [3, 3],
        "collection_status": ["collected"] * 2
    })

    result = assign_dataset_groups(inventory)

    assert result["dataset_group_id"].nunique() == 1


def test_failed_task_has_no_group():
    inventory = pd.DataFrame({
        "dataset_id": [None],
        "collection_status": ["failed"]
    })

    result = assign_dataset_groups(inventory)

    assert result["dataset_group_id"].isna().all()


def test_group_ids_are_stable():
    inventory = pd.DataFrame({
        "dataset_id": [12, 14, 3, 6],
        "collection_status": ["collected"] * 4
    })

    first = assign_dataset_groups(inventory)

    second = assign_dataset_groups(
        inventory.iloc[::-1].reset_index(drop=True)
    )

    first_groups = first.set_index(
        "dataset_id"
    )["dataset_group_id"].to_dict()

    second_groups = second.set_index(
        "dataset_id"
    )["dataset_group_id"].to_dict()

    assert first_groups == second_groups


def test_no_overlapping_group_definitions():
    dataset_ids = []

    for members in DATASET_GROUPS.values():
        dataset_ids.extend(members)

    assert len(dataset_ids) == len(set(dataset_ids))


def test_all_defined_dataset_families():
    for group_id, members in DATASET_GROUPS.items():

        inventory = pd.DataFrame({
            "dataset_id": sorted(members),
            "collection_status": ["collected"] * len(members)
        })

        result = assign_dataset_groups(inventory)

        assert (result["dataset_group_id"] == group_id).all()