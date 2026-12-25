"""Temporary benchmark fixtures only. No artificial scores in published data."""
import csv
import json
import sys

import pandas as pd
import pytest

from src import meta_dataset
from src.benchmark import ALGORITHMS
from src.benchmark.metadata import configuration_name, digest, experiment
from src.benchmark.results import FIELDS, IDENTITY
from src.benchmark.worker import resolve_configs
from src.expanded_dataset import CC18, EXPANDED, build_expanded_dataset, verify_artifacts
from src.meta_features import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def benchmark_fixture():
    with (EXPANDED / "dataset_summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    ledger = pd.read_csv(EXPANDED / "decisions.csv")
    added = set(ledger.loc[ledger.decision == "added", "task_id"])
    original = json.loads((CC18 / "metadata.json").read_text())
    spec = experiment(EXPANDED, summary, {}, 1800)
    spec["versions"] = original["experiment"]["versions"]
    batch = digest(json.dumps(spec, sort_keys=True).encode())[:20]
    configs, rows = {}, []
    for task in summary:
        if int(task["task_id"]) not in added:
            continue
        for name in ALGORITHMS:
            key = configuration_name(task, name, batch)
            configs[key] = dict(algorithm=name, overrides={}, n_classes=int(task["total_n_classes"]))
            run = f"run-{task['task_id']}-{name}"
            row = {k: task[k] for k in IDENTITY}
            row.update(batch_id=batch, session_id="second" if name == "knn" else "first",
                       algorithm=name, configuration=key, run_id=run, split_seed=42,
                       model_seed=None if name == "knn" else 42, elapsed_seconds=2., warnings="[]")
            if task["task_id"] == "189356":
                row.update(status="memory_limit", stage="memory_preflight", error_type="MemoryError", error="over budget")
            else:
                row.update(status="ok", prediction_file=f"predictions/{run}.json",
                           macro_f1=.5, fit_seconds=.3, prediction_seconds=.2)
            rows.append(row)
    session = dict(algorithms=list(ALGORITHMS), versions=spec["versions"], tasks=sorted(added))
    metadata = dict(batch_id=batch, experiment=spec, configurations=resolve_configs(configs),
                    sessions={"first": session, "second": session})
    return json.dumps(metadata), pd.DataFrame(rows[::-1], columns=FIELDS)


@pytest.fixture
def batch(tmp_path, benchmark_fixture):
    metadata, results = benchmark_fixture
    (tmp_path / "metadata.json").write_text(metadata)
    results.to_csv(tmp_path / "results.csv", index=False)
    return tmp_path


def test_complete_expansion(batch, monkeypatch):
    table = build_expanded_dataset(batch)
    original = meta_dataset.build_meta_dataset(CC18)
    assert table.columns.equals(original.columns)
    assert table.shape[0] == 840
    assert table.task_id.nunique() == 168
    assert table.dataset_group_id.nunique() == 145
    assert table.batch_id.nunique() == 2
    assert table.run_id.is_unique
    for _, runs in table.groupby("task_id"):
        assert tuple(runs.algorithm) == ALGORITHMS
        assert len(runs[FEATURE_COLUMNS].drop_duplicates()) == 1
    frozen = table[table.task_id.isin(original.task_id)]
    pd.testing.assert_frame_equal(frozen.drop(columns="dataset_group_id").reset_index(drop=True),
                                  original.drop(columns="dataset_group_id").reset_index(drop=True))
    assert table.loc[table.task_id.isin([29, 146047]), "dataset_group_id"].eq("credit_approval").all()
    assert table[table.task_id == 189356].macro_f1.isna().all()
    assert len(meta_dataset.training_data(table)[1]) == 358 + 475

    output = batch / "expanded.csv"
    monkeypatch.setattr(sys, "argv", ["builder", str(batch), "--expanded", "--output", str(output)])
    meta_dataset.main()
    assert output.read_text() == table.to_csv(index=False)


def test_partial_import_cannot_replace_output(batch, monkeypatch, capsys):
    path = batch / "results.csv"
    pd.read_csv(path).head(7).to_csv(path, index=False)
    assert build_expanded_dataset(batch, check_only=True) is None
    assert "473 pending" in capsys.readouterr().out
    output = batch / "existing.csv"
    output.write_text("previous")
    monkeypatch.setattr(sys, "argv", ["builder", str(batch), "--expanded", "--output", str(output)])
    with pytest.raises(SystemExit):
        meta_dataset.main()
    assert "Incomplete TabZilla batch" in capsys.readouterr().err
    assert output.read_text() == "previous"


@pytest.mark.parametrize("column,value", [
    ("task_id", 3), ("task_id", 3952), ("dataset_id", 123), ("split_id", "other"),
    ("model_seed", 8), ("split_seed", 8), ("configuration", "other"),
    ("batch_id", "other"), ("session_id", "other"), ("macro_f1", -1),
    ("status", "missing"), ("run_id", "ddabe3f7a6ad4d8b81bf3e66af5bfa43"),
])
def test_reject_mismatched_outcomes(batch, column, value):
    path = batch / "results.csv"
    rows = pd.read_csv(path)
    rows.loc[0, column] = value
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError):
        build_expanded_dataset(batch)


def test_reject_duplicate_even_when_count_matches(batch):
    path = batch / "results.csv"
    rows = pd.read_csv(path)
    rows.iloc[0] = rows.iloc[1]
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate task"):
        build_expanded_dataset(batch)


@pytest.mark.parametrize("change", ["versions", "split", "parameters"])
def test_incompatible_batch(batch, change):
    path = batch / "metadata.json"
    metadata = json.loads(path.read_text())
    if change == "parameters":
        next(iter(metadata["configurations"].values()))["parameters"]["max_iter"] = 3
    elif change == "versions":
        metadata["experiment"]["versions"]["xgboost"] = "other"
    else:
        metadata["experiment"]["collection_sha256"]["splits/task_59.json"] = "other"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="setting|parameters"):
        build_expanded_dataset(batch)


def test_prediction_and_split_verification(batch):
    row = pd.read_csv(batch / "results.csv").iloc[0].to_dict()
    split = batch / row["split_file"]
    split.parent.mkdir()
    split.write_text(json.dumps({"test_positions": [3, 5]}))
    hashes = {row["split_file"]: digest(split.read_bytes())}
    prediction = batch / row["prediction_file"]
    prediction.parent.mkdir()
    row.update(training_labels="[0, 1]", total_n_classes=2, macro_f1=1.)
    saved = {k: str(v) for k, v in row.items()}
    saved.update(y_pred=[0, 1], y_true=[0, 1], test_positions=[3, 5])
    prediction.write_text(json.dumps(saved))
    runs = pd.DataFrame([row])
    verify_artifacts(batch, runs, hashes)
    saved["y_pred"] = [1, 1]
    prediction.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Macro-F1"):
        verify_artifacts(batch, runs, hashes)
    split.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        verify_artifacts(batch, runs, hashes)


def test_published_expansion_rebuilds_from_both_compact_batches():
    table = build_expanded_dataset(CC18.parent / "tabzilla")
    assert table.to_csv(index=False) == (EXPANDED / "meta_dataset.csv").read_text()
    assert len(table) == 840 and table.run_id.nunique() == 840
    assert len(meta_dataset.training_data(table)[1]) == 823
    complete = table.groupby("task_id").macro_f1.count().eq(len(ALGORITHMS))
    assert complete.sum() == 160
    assert table[table.task_id.isin(complete[complete].index)].dataset_group_id.nunique() == 137
    assert table.status.value_counts().to_dict() == {
        "ok": 823, "memory_limit": 10, "timeout": 6, "error": 1,
    }
