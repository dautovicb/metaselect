"""Check that all benchmark inputs describe the same tasks."""
import json

import pandas as pd
import pytest

from src.benchmark import ALGORITHMS
from src.meta_dataset import DATA_DIR, SPLIT, build_meta_dataset, check_outcome
from src.meta_features import FEATURE_COLUMNS


def test_published_table_matches_inputs():
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    tasks = pd.read_csv(DATA_DIR / "dataset_summary.csv")
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv")
    splits = pd.read_csv(DATA_DIR / "splits.csv")
    features = pd.read_csv(DATA_DIR / "meta_features.csv")

    assert len(tasks) == tasks.task_id.nunique() == 168
    assert set(tasks.task_id) == set(splits.task_id) == set(table.task_id)
    assert splits.task_id.is_unique and splits.split_sha256.str.len().eq(64).all()
    assert table.groupby("task_id").algorithm.apply(set).eq(set(ALGORITHMS)).all()
    assert len(table) == 840
    assert table.run_id.is_unique
    assert table.macro_f1.count() == 823
    assert table.status.eq("ok").equals(table.macro_f1.notna())
    assert table.macro_f1.dropna().between(0, 1).all()

    expected = inventory[SPLIT + ["dataset_group_id"]].merge(features, on=SPLIT, validate="one_to_one")
    columns = SPLIT + ["dataset_group_id"] + FEATURE_COLUMNS
    actual = table[columns].drop_duplicates().sort_values(SPLIT, ignore_index=True)
    pd.testing.assert_frame_equal(actual, expected[columns].sort_values(SPLIT, ignore_index=True))


def test_new_batch_requires_every_algorithm(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({}))
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    raw = table.drop(columns=FEATURE_COLUMNS + ["dataset_name", "dataset_group_id"])
    raw.iloc[1:].to_csv(tmp_path / "results.csv", index=False)
    with pytest.raises(ValueError, match="one result per algorithm"):
        build_meta_dataset(tmp_path)


def test_failure_cannot_supply_a_score():
    failed = dict(status="timeout", elapsed_seconds=1800, error="Time limit", macro_f1=0)
    with pytest.raises(ValueError, match="empty score"):
        check_outcome(failed)
