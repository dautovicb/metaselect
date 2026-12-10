import json
import pandas as pd

from src.dataset_audit import (
    audit_class_distribution,
    validate_partitions,
    audit_feature_types,
    assess_task_usability
)


def test_class_imbalance_flags():
    inventory = pd.DataFrame({
        "task_id": [1, 2, 3],
        "split_id": ["holdout_0"] * 3
    })

    meta_features = pd.DataFrame({
        "task_id": [1, 2, 3],
        "split_id": ["holdout_0"] * 3,
        "n_classes": [2, 2, 2],
        "majority_class_ratio": [0.5, 0.8, 0.95],
        "minority_class_ratio": [0.5, 0.2, 0.05],
        "imbalance_ratio": [1, 4, 19],
        "class_entropy": [1.0, 0.72, 0.29]
    })

    result = audit_class_distribution(
        inventory, meta_features
    )

    assert result["class_imbalance_flag"].tolist() == [
        "low", "moderate", "high"
    ]


def test_valid_partition(tmp_path):
    split = {
        "task_id": 1,
        "dataset_id": 10,
        "split_id": "holdout_0",
        "train_positions": [0, 1, 2, 3],
        "test_positions": [4]
    }

    (tmp_path / "split.json").write_text(
        json.dumps(split), encoding="utf-8"
    )

    inventory = pd.DataFrame([{
        "task_id": 1,
        "dataset_id": 10,
        "split_id": "holdout_0",
        "collection_status": "collected",
        "split_file": "split.json",
        "total_n_samples": 5,
        "train_rows": 4,
        "test_rows": 1
    }])

    result = validate_partitions(inventory, tmp_path)

    assert result.loc[0, "partition_status"] == "valid"


def test_overlapping_partition(tmp_path):
    split = {
        "task_id": 1,
        "dataset_id": 10,
        "split_id": "holdout_0",
        "train_positions": [0, 1, 2, 3],
        "test_positions": [3]
    }

    (tmp_path / "split.json").write_text(
        json.dumps(split), encoding="utf-8"
    )

    inventory = pd.DataFrame([{
        "task_id": 1,
        "dataset_id": 10,
        "split_id": "holdout_0",
        "collection_status": "collected",
        "split_file": "split.json",
        "total_n_samples": 5,
        "train_rows": 4,
        "test_rows": 1
    }])

    result = validate_partitions(inventory, tmp_path)

    assert result.loc[0, "partition_status"] == "invalid"

    assert "Train/test overlap" in result.loc[
        0, "partition_issues"
    ]


def test_feature_types():
    inventory = pd.DataFrame({
        "task_id": [1, 2, 3],
        "split_id": ["holdout_0"] * 3,
        "collection_status": ["collected"] * 3,
        "total_n_features": [2, 2, 2],
        "categorical_columns": [
            '[]', '["a"]', '["a", "b"]'
        ]
    })

    meta_features = pd.DataFrame({
        "task_id": [1, 2, 3],
        "split_id": ["holdout_0"] * 3,
        "n_features": [2, 2, 2],
        "numeric_ratio": [1.0, 0.5, 0.0]
    })

    result = audit_feature_types(
        inventory, meta_features
    )

    assert result["feature_type"].tolist() == [
        "numeric", "mixed", "non_numeric"
    ]

    assert (result["feature_type_flag"] == "ok").all()


def test_categorical_declaration_mismatch():
    inventory = pd.DataFrame([{
        "task_id": 1,
        "split_id": "holdout_0",
        "collection_status": "collected",
        "total_n_features": 4,
        "categorical_columns": '["a"]'
    }])

    meta_features = pd.DataFrame([{
        "task_id": 1,
        "split_id": "holdout_0",
        "n_features": 4,
        "numeric_ratio": 0.5
    }])

    result = audit_feature_types(
        inventory, meta_features
    )

    assert result.loc[0, "feature_type_flag"] == "flagged"

    assert result.loc[
        0, "categorical_declaration_status"
    ] == "flagged"


def test_usable_task():
    inventory = pd.DataFrame([{
        "collection_status": "collected",
        "partition_status": "valid",
        "total_n_features": 10,
        "n_classes": 2,
        "total_n_classes": 2,
        "train_rows": 80,
        "test_rows": 20,
        "dataset_group_id": "openml_1",
        "failure_reason": ""
    }])

    result = assess_task_usability(inventory)

    assert result.loc[0, "usability_status"] == "usable"
    assert result.loc[0, "exclusion_reason"] == ""


def test_invalid_partition_excludes_task():
    inventory = pd.DataFrame([{
        "collection_status": "collected",
        "partition_status": "invalid",
        "total_n_features": 10,
        "n_classes": 2,
        "total_n_classes": 2,
        "train_rows": 80,
        "test_rows": 20,
        "dataset_group_id": "openml_1",
        "failure_reason": ""
    }])

    result = assess_task_usability(inventory)

    assert result.loc[0, "usability_status"] == "excluded"

    assert "Invalid or unavailable partition" in result.loc[
        0, "exclusion_reason"
    ]


def test_failed_collection_excludes_task():
    inventory = pd.DataFrame([{
        "collection_status": "failed",
        "failure_reason": "Download failed"
    }])

    result = assess_task_usability(inventory)

    assert result.loc[0, "usability_status"] == "excluded"

    assert "Download failed" in result.loc[
        0, "exclusion_reason"
    ]