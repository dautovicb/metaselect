import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import collect_datasets as collection
from src.meta_features import extract_meta_features


def test_split_is_reproducible_and_stratified():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0] * 50 + [1] * 50)
    train, test, strategy, reason = collection.split_dataset(X, y)
    repeated = collection.split_dataset(X, y)
    assert np.array_equal(train, repeated[0])
    assert np.array_equal(test, repeated[1])
    assert (len(train), len(test)) == (80, 20)
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(range(100))
    assert y.iloc[train].value_counts().to_dict() == {0: 40, 1: 40}
    assert strategy == "stratified_shuffle" and reason == ""


def test_split_fallback_is_deterministic():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series([0] * 9 + [1])
    first = collection.split_dataset(X, y)
    second = collection.split_dataset(X, y)
    assert first[2] == "unstratified_shuffle"
    assert first[3]
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_pipeline_training_only_and_failure_audit(monkeypatch, tmp_path):
    X = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, dtype=float)})
    y = pd.Series([0, 1] * 10)
    train, test, _, _ = collection.split_dataset(X, y)
    # Put extreme values and missingness only in test rows. Training descriptors
    # must match an independent extraction on the unchanged training partition.
    X.loc[test, "a"] = 1e12
    X.loc[test, "b"] = np.nan
    expected = extract_meta_features(X.iloc[train], y.iloc[train])
    dataset = SimpleNamespace(name="synthetic", version=1, md5_checksum="test",
                              get_data=lambda **kwargs: (X.copy(), y.copy(), [], []))
    task = SimpleNamespace(task_type_id=collection.openml.tasks.TaskType.SUPERVISED_CLASSIFICATION,
                           dataset_id=12, target_name="label",
                           get_dataset=lambda: dataset)
    monkeypatch.setattr(collection.openml.study, "get_suite", lambda suite_id: SimpleNamespace(tasks=[2, 1]))

    def get_task(task_id, **kwargs):
        assert kwargs["download_splits"] is False
        if task_id == 1:
            raise RuntimeError("synthetic download failure")
        return task

    monkeypatch.setattr(collection.openml.tasks, "get_task", get_task)
    monkeypatch.setattr(collection.openml.config, "set_root_cache_directory", lambda path: None)
    manifest = collection.collect_datasets(1, tmp_path, tmp_path / "cache")
    result = pd.read_csv(tmp_path / "meta_features.csv").iloc[0]
    for feature, value in expected.items():
        assert np.isclose(result[feature], value)
    assert result["n_samples"] == 16
    assert result["missing_ratio"] == 0
    assert manifest["successful_datasets"] == 1
    failure = pd.read_csv(tmp_path / "failed_datasets.csv").iloc[0]
    assert failure["task_id"] == 1
    assert failure["reason"] == "synthetic download failure"
    summary = pd.read_csv(tmp_path / "dataset_summary.csv").iloc[0]
    assert summary["total_n_samples"] == 20
    assert list(result.index) == ["task_id", "split_id"] + collection.FEATURE_COLUMNS
    assert "python_version" not in summary.index
    assert manifest["extraction_schema_version"] == 2
    split = json.loads((tmp_path / summary["split_file"]).read_text())
    assert split["train_positions"] == train.tolist()
    assert split["test_positions"] == test.tolist()


def test_suite_failure_still_writes_auditable_outputs(monkeypatch, tmp_path):
    def fail(suite_id):
        raise ConnectionError("offline")

    monkeypatch.setattr(collection.openml.study, "get_suite", fail)
    monkeypatch.setattr(collection.openml.config, "set_root_cache_directory", lambda path: None)
    manifest = collection.collect_datasets(1, tmp_path, tmp_path / "cache")
    assert manifest["successful_datasets"] == 0
    assert pd.read_csv(tmp_path / "meta_features.csv").empty
    assert pd.read_csv(tmp_path / "dataset_summary.csv").empty
    assert pd.read_csv(tmp_path / "failed_datasets.csv").iloc[0]["stage"] == "suite"


def test_split_rejects_missing_training_class(monkeypatch):
    def forced_split(*args, **kwargs):
        if kwargs["stratify"] is not None:
            raise ValueError("Cannot stratify")
        return np.array([0, 1]), np.array([2])
    monkeypatch.setattr(collection, "train_test_split", forced_split)
    with pytest.raises(ValueError, match="every target class"):
        collection.split_dataset(pd.DataFrame({"a": [1, 2, 3]}), pd.Series([0, 0, 1]))
