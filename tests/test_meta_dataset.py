import json

import pandas as pd
import pytest

from src import meta_dataset
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import build_meta_dataset, summarize_results, training_data
from src.meta_features import FEATURE_COLUMNS

PILOT = ROOT / "reports/pilot"


@pytest.fixture
def batch(tmp_path):
    # edit a copy so each test starts with the same real outcomes.
    for name in ["results.csv", "metadata.json"]:
        (tmp_path / name).write_bytes((PILOT / name).read_bytes())
    return tmp_path


def test_pilot_inputs_and_groups():
    table = build_meta_dataset(PILOT, pilot=True)
    inputs, scores = training_data(table)
    assert len(table) == 50
    saved = PILOT / "meta_dataset.csv"
    assert table.to_csv(index=False) == saved.read_text()
    assert table.dataset_group_id.nunique() == 6
    assert table[table.dataset_name.str.startswith("mfeat-")].dataset_group_id.nunique() == 1
    assert list(inputs) == FEATURE_COLUMNS + ["algorithm"]
    assert set(inputs.algorithm) == set(ALGORITHMS)
    assert scores.equals(table.macro_f1)
    chess = inputs[table.task_id == 3]
    assert chess.n_samples.eq(2556).all()
    assert chess.mean_absolute_correlation.isna().all()


def test_failure_stays_visible_but_has_no_target(batch, capsys):
    results = pd.read_csv(batch / "results.csv", dtype={"stage": str, "error": str})
    results.loc[0, ["status", "stage", "error"]] = ["timeout", "fit", "Too slow"]
    results.loc[0, ["macro_f1", "fit_seconds", "prediction_seconds"]] = None
    results.to_csv(batch / "results.csv", index=False)

    table = build_meta_dataset(batch, pilot=True)
    inputs, scores = training_data(table)
    assert len(table) == 50
    assert table.loc[0, "error"] == "Too slow"
    assert len(inputs) == len(scores) == 49
    assert 0 not in scores.index
    summarize_results(table)
    output = capsys.readouterr().out
    assert "timeout" in output
    assert "Splits excluded from comparisons 1" in output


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
    results = pd.read_csv(batch / "results.csv")
    results.loc[0, column] = value
    results.to_csv(batch / "results.csv", index=False)
    with pytest.raises(ValueError):
        build_meta_dataset(batch, pilot=True)


def test_duplicate_and_missing_results(batch):
    results = pd.read_csv(batch / "results.csv")
    for rows in [results.iloc[1:], pd.concat([results, results.iloc[:1]])]:
        rows.to_csv(batch / "results.csv", index=False)
        with pytest.raises(ValueError, match="one result per algorithm"):
            build_meta_dataset(batch, pilot=True)


def test_same_split_name_with_different_rows(batch):
    path = batch / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["experiment"]["collection_sha256"]["splits/task_3.json"] = "different"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different collection"):
        build_meta_dataset(batch, pilot=True)


def test_missing_or_duplicate_feature_rows(tmp_path, monkeypatch):
    data = meta_dataset.DATA_DIR
    inventory = "benchmark_inventory.csv"
    (tmp_path / inventory).write_bytes((data / inventory).read_bytes())
    features = pd.read_csv(data / "meta_features.csv")
    monkeypatch.setattr(meta_dataset, "DATA_DIR", tmp_path)

    for rows in [features.iloc[1:], pd.concat([features, features.iloc[:1]])]:
        rows.to_csv(tmp_path / "meta_features.csv", index=False)
        with pytest.raises(ValueError, match="no matching|not unique"):
            build_meta_dataset(PILOT, pilot=True)


def test_unreadable_split_keeps_failures_but_cannot_supply_scores(batch):
    path = batch / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["experiment"]["collection_sha256"]["splits/task_3.json"] = None
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different collection"):
        build_meta_dataset(batch, pilot=True)

    results = pd.read_csv(batch / "results.csv", dtype={"stage": str, "error": str})
    chess = results.task_id == 3
    results.loc[chess, ["status", "stage"]] = ["invalid_input", "split"]
    results.loc[chess, "error"] = "Missing split"
    results.loc[chess, ["macro_f1", "fit_seconds", "prediction_seconds"]] = None
    results.to_csv(batch / "results.csv", index=False)

    table = build_meta_dataset(batch, pilot=True)
    inputs, scores = training_data(table)
    assert (table.status == "invalid_input").sum() == 5
    assert len(inputs) == len(scores) == 45


def test_pilot_alone_cannot_pass_as_full_collection():
    with pytest.raises(ValueError, match="one result per algorithm for task 28"):
        build_meta_dataset(PILOT)


def test_full_suite_matches_saved_table(capsys):
    table = build_meta_dataset(ROOT / "reports/cc18")
    assert table.to_csv(index=False) == (meta_dataset.DATA_DIR / "meta_dataset.csv").read_text()
    assert len(table) == 360
    assert table.task_id.nunique() == 72
    assert table.dataset_group_id.nunique() == 59
    assert not table.duplicated(["task_id", "split_id", "algorithm"]).any()

    inputs, scores = training_data(table)
    assert list(inputs) == FEATURE_COLUMNS + ["algorithm"]
    assert len(inputs) == len(scores) == 358
    assert scores.between(0, 1).all()
    failures = table[table.status != "ok"]
    assert set(failures.task_id) == {167121, 167124}
    assert failures.status.eq("timeout").all()
    assert failures.algorithm.eq("xgboost").all()
    assert failures.macro_f1.isna().all()

    summarize_results(table)
    summary = capsys.readouterr().out
    assert "Eligible tasks 70" in summary
    assert "Eligible groups 57" in summary
