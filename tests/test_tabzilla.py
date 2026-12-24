import os
from types import SimpleNamespace

import pandas as pd
import pytest

from src import tabzilla
from src.datasets import loader
from src.datasets.groups import assign_dataset_groups


def test_duplicate_ids_checksums_and_reordered_content(monkeypatch):
    def sample(row, cache):
        order = [1, 0] if row["task_id"] == 4 else [0, 1]
        labels = [1, 1] if row["task_id"] == 5 else [1, 0]
        return pd.DataFrame({"x": [10, 20]}).iloc[order], pd.Series(labels).iloc[order]

    monkeypatch.setattr(tabzilla, "load_saved_task", sample)
    rows = [dict(task_id=i, dataset_id=d, dataset_md5=md5, total_n_samples=2,
                 total_n_features=1)
            for i, d, md5 in [(1, 10, "a"), (2, 10, ""), (3, 30, "a"),
                              (4, 40, ""), (5, 50, "")]]
    assert tabzilla.deduplicate(rows, None) == {
        2: (1, "dataset_id"), 3: (1, "dataset_md5"), 4: (1, "same labeled rows"),
    }


def test_expanded_families_leave_cc18_groups_unchanged():
    rows = pd.DataFrame({"dataset_id": [25, 27, 554, 1038, 29, 258],
                         "collection_status": ["collected"] * 6})
    assert assign_dataset_groups(rows).dataset_group_id.nunique() == 6
    expanded = assign_dataset_groups(rows, tabzilla=True)
    assert expanded.dataset_group_id.tolist() == [
        "horse_colic", "horse_colic", "mnist_digits", "mnist_digits",
        "credit_approval", "credit_approval",
    ]


def test_arff_selection_is_scoped_to_download(monkeypatch):
    monkeypatch.setenv("OPENML_SKIP_PARQUET", "false")

    def fail():
        assert os.environ["OPENML_SKIP_PARQUET"] == "true"
        raise ValueError("offline")

    with pytest.raises(ValueError, match="offline"):
        loader.load_dataset(SimpleNamespace(dataset_id=41169, get_dataset=fail))
    assert os.environ["OPENML_SKIP_PARQUET"] == "false"


def test_explicit_task_collection_deduplicates_and_skips_suite(monkeypatch, tmp_path):
    from src.datasets import collection

    monkeypatch.setattr(collection, "configure_cache", lambda path: None)
    monkeypatch.setattr(collection.openml.study, "get_suite", lambda _: pytest.fail("suite lookup"))
    monkeypatch.setattr(collection, "classification_task", lambda task_id: SimpleNamespace(
        dataset_id=task_id, target_name="class"))
    X = pd.DataFrame({"x": range(20)})
    y = pd.Series([0, 1] * 10)
    monkeypatch.setattr(collection, "load_dataset", lambda task: (
        SimpleNamespace(name="sample", version=1), X, y, []))
    manifest = collection.collect_datasets(3, tmp_path, tasks=[10, 5, 10])
    assert manifest["suite_id"] is None
    assert manifest["attempted_task_ids"] == [5, 10]
    assert manifest["successful_datasets"] == 2
