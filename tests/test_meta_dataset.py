import json
from shutil import copy

import pandas as pd
import pytest

from src import meta_dataset
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import build_meta_dataset, summarize_results, training_data
from src.meta_features import FEATURE_COLUMNS

PILOT = ROOT / "reports/pilot"
CC18 = ROOT / "reports/cc18"


@pytest.fixture
def batch(tmp_path):
    # keep the real results safe when a test changes a score or a split.
    copy(PILOT / "results.csv", tmp_path)
    copy(PILOT / "metadata.json", tmp_path)
    return tmp_path


def set_chess_split_hash(batch, value):
    path = batch / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["experiment"]["collection_sha256"]["splits/task_3.json"] = value
    path.write_text(json.dumps(metadata))


def test_pilot_inputs_and_groups():
    table = build_meta_dataset(PILOT, pilot=True)
    inputs, scores = training_data(table)
    assert len(table) == 50
    assert table.to_csv(index=False) == (PILOT / "meta_dataset.csv").read_text()
    assert list(inputs) == FEATURE_COLUMNS + ["algorithm"]
    assert set(inputs.algorithm) == set(ALGORITHMS)
    assert scores.equals(table.macro_f1)

    # the mfeat tasks describe the same digits, so they must stay together.
    digits = table[table.dataset_name.str.startswith("mfeat-")]
    assert digits.dataset_group_id.nunique() == 1
    assert table.dataset_group_id.nunique() == 6

    # chess has no numeric columns. a blank correlation is correct here.
    chess = inputs[table.task_id == 3]
    assert chess.n_samples.eq(2556).all()
    assert chess.mean_absolute_correlation.isna().all()


def test_full_suite_matches_saved_table():
    table = build_meta_dataset(CC18)
    saved = meta_dataset.DATA_DIR / "meta_dataset.csv"
    assert table.to_csv(index=False) == saved.read_text()
    assert len(table) == 360
    assert table.task_id.nunique() == 72
    assert table.dataset_group_id.nunique() == 59
    assert not table.duplicated(["task_id", "split_id", "algorithm"]).any()

    inputs, scores = training_data(table)
    assert list(inputs) == FEATURE_COLUMNS + ["algorithm"]
    assert len(inputs) == len(scores) == 358
    assert scores.between(0, 1).all()


def test_timeouts_stay_visible_but_have_no_score():
    table = build_meta_dataset(CC18)
    failures = table[table.status != "ok"]
    assert len(failures) == 2
    assert set(failures.task_id) == {167121, 167124}
    assert failures.algorithm.eq("xgboost").all()
    assert failures.status.eq("timeout").all()
    assert failures.stage.eq("fit").all()
    assert failures.error.eq("Exceeded 1800 seconds").all()
    assert failures.macro_f1.isna().all()

    # we can still learn from the other four models on each of these tasks.
    for task in failures.task_id:
        rows = table[table.task_id == task]
        inputs, scores = training_data(rows)
        assert len(inputs) == len(scores) == 4
        assert "xgboost" not in inputs.algorithm.values
        assert scores.notna().all()


def test_comparisons_need_all_five_scores(capsys):
    # including partial tasks would give some models a different set of tasks.
    summarize_results(build_meta_dataset(CC18))
    output = capsys.readouterr().out
    assert "timeout" in output
    assert "Splits excluded from comparisons 2" in output
    assert "Eligible tasks 70" in output
    assert "Eligible groups 57" in output


@pytest.mark.parametrize("column,value", [
    ("split_id", "wrong_split"),
    ("dataset_version", 99),
    ("algorithm", "unknown"),
    ("configuration", "wrong_config"),
    ("batch_id", "other_batch"),
    ("session_id", "other_session"),
    ("prediction_file", None),
    ("fit_seconds", -1),
    ("prediction_seconds", None),
    ("elapsed_seconds", float("inf")),
    ("macro_f1", None),
    ("macro_f1", 1.1),
    ("status", "error"),
])
def test_rejects_mismatched_results(batch, column, value):
    path = batch / "results.csv"
    results = pd.read_csv(path)
    results.loc[0, column] = value
    results.to_csv(path, index=False)
    with pytest.raises(ValueError):
        build_meta_dataset(batch, pilot=True)


def test_pilot_alone_cannot_pass_as_full_collection():
    with pytest.raises(ValueError, match="one result per algorithm for task 28"):
        build_meta_dataset(PILOT)


def missing_and_duplicate_rows(table):
    missing = table.drop(index=0)
    duplicate = pd.concat([table, table.head(1)])
    return missing, duplicate


def test_duplicate_and_missing_results(batch):
    path = batch / "results.csv"
    results = pd.read_csv(path)
    for rows in missing_and_duplicate_rows(results):
        rows.to_csv(path, index=False)
        with pytest.raises(ValueError, match="one result per algorithm"):
            build_meta_dataset(batch, pilot=True)


def test_missing_or_duplicate_feature_rows(tmp_path, monkeypatch):
    copy(meta_dataset.DATA_DIR / "benchmark_inventory.csv", tmp_path)
    features = pd.read_csv(meta_dataset.DATA_DIR / "meta_features.csv")
    monkeypatch.setattr(meta_dataset, "DATA_DIR", tmp_path)

    for rows in missing_and_duplicate_rows(features):
        rows.to_csv(tmp_path / "meta_features.csv", index=False)
        with pytest.raises(ValueError, match="no matching|not unique"):
            build_meta_dataset(PILOT, pilot=True)


def test_same_split_name_with_different_rows(batch):
    set_chess_split_hash(batch, "different")
    with pytest.raises(ValueError, match="different collection"):
        build_meta_dataset(batch, pilot=True)


def test_unreadable_split_keeps_failures_but_cannot_supply_scores(batch):
    set_chess_split_hash(batch, None)
    with pytest.raises(ValueError, match="different collection"):
        build_meta_dataset(batch, pilot=True)

    # without a split, none of the five models could have trained on chess.
    path = batch / "results.csv"
    results = pd.read_csv(path, dtype={"stage": str, "error": str})
    chess = results.task_id == 3
    results.loc[chess, "status"] = "invalid_input"
    results.loc[chess, "stage"] = "split"
    results.loc[chess, "error"] = "Missing split"
    results.loc[chess, ["macro_f1", "fit_seconds", "prediction_seconds"]] = None
    results.to_csv(path, index=False)

    table = build_meta_dataset(batch, pilot=True)
    inputs, scores = training_data(table)
    assert (table.status == "invalid_input").sum() == 5
    assert len(inputs) == len(scores) == 45
