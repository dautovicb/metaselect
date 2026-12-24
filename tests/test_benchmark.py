import csv
import json
import pickle
from pathlib import Path
import subprocess

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src import benchmark
from src.benchmark import execution, runner
from src.datasets.splits import partitions


@pytest.fixture
def collection(tmp_path):
    row = dict(task_id="11", dataset_id="4", dataset_version="1", split_id="holdout_0",
               split_file="11.json", total_n_samples="10", train_rows="8", test_rows="2",
               total_n_classes="3", split_strategy="unstratified_shuffle",
               split_fallback_reason="rare", categorical_columns="[]")
    split = dict(task_id=11, dataset_id=4, split_id="holdout_0", split_seed=42, test_size=0.2,
                 strategy="unstratified_shuffle", fallback_reason="rare",
                 train_positions=[1, 2, 3, 4, 5, 6, 7, 8], test_positions=[9, 0])
    (tmp_path / "11.json").write_text(json.dumps(split))
    pd.DataFrame([row]).to_csv(tmp_path / "dataset_summary.csv", index=False)
    return row, split


def read_results(folder):
    with (folder / "results.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_saved_rows_scores_failures_and_resume(collection, tmp_path, monkeypatch):
    row, split = collection

    def stage(directory, *args):
        index = range(100, 110)
        X = pd.DataFrame({"x": range(10)}, index=index)
        y = pd.Series(list("aaaacbbbbb"), index=index)
        with (directory / "data.pkl").open("wb") as stream:
            pickle.dump((X, y, *partitions(row, split)), stream)
        return dict(status="ok", warnings=[])

    monkeypatch.setattr(runner, "prepare", stage)
    configs = {"knn": {"n_neighbors": 20}}
    args = (tmp_path, tmp_path / "out", [11], ["decision_tree", "knn", "logistic_regression"])
    folder = benchmark.run(*args, configs)
    first, failed, last = read_results(folder)
    assert failed["status"] == "error" and failed["stage"] == "predict"
    assert failed["traceback"] and failed["error_type"]
    for field in ("macro_f1", "fit_seconds", "prediction_seconds", "prediction_file"):
        assert failed[field] == ""
    for record in (first, last):
        assert record["status"] == "ok"
        saved = json.loads((folder / record["prediction_file"]).read_text())
        assert saved["test_positions"] == [9, 0]
        assert saved["y_true"] == ["b", "a"]
        assert json.loads(record["absent_classes"]) == ["c"]
        assert json.loads(record["test_counts"]) == [1, 1, 0]
        score = f1_score(saved["y_true"], saved["y_pred"], labels=["a", "b", "c"],
                         average="macro", zero_division=0)
        assert score == float(record["macro_f1"])
    assert benchmark.run(*args, configs) == folder
    assert read_results(folder) == [first, failed, last]
    metadata = json.loads((folder / "metadata.json").read_text())
    assert len(metadata["sessions"]) == 2
    assert metadata["experiment"]["versions"]["xgboost"]
    assert metadata["configurations"][last["configuration"]]["parameters"]["criterion"] == "gini"
    other = benchmark.run(*args[:3], ["decision_tree"], {"decision_tree": {"max_depth": 1}})
    assert other != folder
    assert read_results(other)[0]["configuration"] != last["configuration"]


def test_invalid_input_all_candidates(collection, tmp_path):
    (tmp_path / "11.json").unlink()
    folder = benchmark.run(tmp_path, tmp_path / "out", None, ["knn", "xgboost"], {})
    rows = read_results(folder)
    assert len(rows) == 2
    assert all(r["status"] == "invalid_input" and not r["macro_f1"] for r in rows)


@pytest.mark.parametrize("key,value", [
    ("task_id", 12), ("split_seed", 43), ("test_size", 0.3),
    ("test_positions", [9, 1]), ("test_positions", [9, False]),
    ("test_positions", [9, 9]), ("test_positions", []),
])
def test_reject_invalid_split(collection, key, value):
    row, split = collection
    split[key] = value
    with pytest.raises(ValueError):
        partitions(row, split)


def test_timeout_and_oom(tmp_path, monkeypatch):
    result = execution.run_worker(tmp_path, {}, 0.001)
    assert result["status"] == "timeout"
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], -9, "", ""))
    monkeypatch.setattr(execution, "oom_kills", iter([0, 1]).__next__)
    assert execution.run_worker(tmp_path, {}, 10)["status"] == "memory_limit"


def test_preparation_timeout_is_separate_from_candidate_budget(collection, tmp_path, monkeypatch):
    def stalled_download(directory, job, timeout):
        if "configurations" in job:
            return dict(status="ok", configurations=job["configurations"])
        assert "cache" in job and timeout == 600
        return dict(status="timeout", stage="download", error_type="TimeoutExpired",
                    error=f"Exceeded {timeout} seconds", elapsed_seconds=timeout)

    monkeypatch.setattr(execution, "run_worker", stalled_download)
    folder = benchmark.run(tmp_path, tmp_path / "out", [11], ["knn", "decision_tree"], {})
    spec = json.loads((folder / "metadata.json").read_text())["experiment"]
    assert spec["preparation_timeout_seconds"] == 600
    assert spec["timeout_seconds"] == 1800
    rows = read_results(folder)
    assert len(rows) == 2
    for row in rows:
        assert row["status"] == "invalid_input" and row["stage"] == "download"
        assert row["error_type"] == "TimeoutExpired" and "600" in row["error"]
        assert not row["macro_f1"] and not row["prediction_file"]


def test_custom_cache_passed_to_worker_and_recorded(collection, tmp_path, monkeypatch):
    cache = tmp_path / "My Drive" / "openml"

    def fake_worker(directory, job, timeout):
        if "configurations" in job:
            return dict(status="ok", configurations=job["configurations"])
        assert job["cache"] == str(cache.resolve())
        return dict(status="invalid_input", stage="download", error="offline")

    monkeypatch.setattr(execution, "run_worker", fake_worker)
    args = (tmp_path, tmp_path / "out", [11], ["decision_tree"], {})
    folder = benchmark.run(*args, cache_dir=cache)
    metadata = json.loads((folder / "metadata.json").read_text())
    assert next(iter(metadata["sessions"].values()))["cache_directory"] == str(cache.resolve())
    sources = metadata["experiment"]["source_sha256"]
    assert {"src/datasets/loader.py", "src/datasets/splits.py",
            "src/benchmark/runner.py", "src/benchmark/worker.py"} <= sources.keys()
    assert benchmark.run(*args, cache_dir=tmp_path / "another") == folder
    assert len(read_results(folder)) == 1


def test_preflight_uses_training_tokens_only(monkeypatch):
    from src.benchmark import memory

    X = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["M", None, "M", "held-out"]})
    monkeypatch.setattr(memory, "available_bytes", lambda: 72)
    memory.check_matrix(X, [0, 1, 2], ["b"])
    monkeypatch.setattr(memory, "available_bytes", lambda: 71)
    with pytest.raises(MemoryError, match="3 x 3.*72 bytes.*71 available"):
        memory.check_matrix(X, [0, 1, 2], ["b"])


def test_preflight_uses_remaining_cgroup_budget(tmp_path, monkeypatch):
    from src.benchmark import memory

    monkeypatch.setattr(memory, "hardware", lambda: {"ram_bytes": 99999})
    proc = tmp_path / "meminfo"
    proc.write_text("MemAvailable: 10 kB\n")
    (tmp_path / "memory.max").write_text("15000")
    (tmp_path / "memory.current").write_text("9000")
    assert memory.available_bytes(proc, tmp_path) == 6000
    (tmp_path / "memory.max").write_text("max")
    assert memory.available_bytes(proc, tmp_path) == 10240


def test_preflight_failure_recorded_once_per_candidate(collection, tmp_path, monkeypatch):
    from src import datasets
    from src.benchmark import memory, worker

    monkeypatch.setattr(datasets, "load_saved_task", lambda *_: (
        pd.DataFrame({"x": range(10)}), pd.Series(list("aaaacbbbbb"))))
    monkeypatch.setattr(memory, "available_bytes", lambda: 1)
    calls = []

    def local_worker(directory, job, timeout):
        assert "algorithm" not in job
        if "cache" in job:
            calls.append(job)
        (directory / "job.json").write_text(json.dumps(job))
        worker.main(directory)
        return json.loads((directory / "out.json").read_text())

    monkeypatch.setattr(execution, "run_worker", local_worker)
    args = (tmp_path, tmp_path / "out", [11], list(benchmark.ALGORITHMS), {})
    folder = benchmark.run(*args)
    assert benchmark.run(*args) == folder
    assert len(calls) == 1
    rows = read_results(folder)
    assert len(rows) == 5
    for row in rows:
        assert row["status"] == "memory_limit" and row["stage"] == "memory_preflight"
        assert "64 bytes" in row["error"] and not row["macro_f1"]


def test_pinned_split_restoration_and_resume(collection, tmp_path, monkeypatch):
    from src import datasets
    from src.benchmark import metadata, worker
    from src.datasets.splits import split_bytes, split_dataset

    row, _ = collection
    X = pd.DataFrame({"x": range(10)})
    y = pd.Series(list("aaaabbbccc"))
    train, test, strategy, reason = split_dataset(X, y)
    row.update(split_strategy=strategy, split_fallback_reason=reason)
    pd.DataFrame([row]).to_csv(tmp_path / "dataset_summary.csv", index=False)
    split = tmp_path / "11.json"
    split.unlink()
    data = split_bytes(11, 4, train, test, strategy, reason)
    ledger = tmp_path / "decisions.csv"
    ledger.write_text("task_id,decision,split_sha256\n11,added," + metadata.digest(data) + "\n")
    monkeypatch.setattr(datasets, "load_saved_task", lambda *_: (X, y))

    def local_worker(directory, job, timeout):
        (directory / "job.json").write_text(json.dumps(job))
        worker.main(directory)
        return json.loads((directory / "out.json").read_text())

    monkeypatch.setattr(execution, "run_worker", local_worker)
    args = (tmp_path, tmp_path / "out", [11], ["decision_tree"], {})
    folder = benchmark.run(*args)
    assert (folder / "11.json").read_bytes() == data
    assert not split.exists()
    saved = read_results(folder)
    assert saved[0]["status"] == "ok"
    split.write_bytes(data)
    assert benchmark.run(*args) == folder
    assert read_results(folder) == saved
    split.unlink()
    ledger.write_text("task_id,decision,split_sha256\n11,added," + "0" * 64 + "\n")
    other = benchmark.run(*args)
    assert other != folder
    failure, = read_results(other)
    assert failure["stage"] == "split" and failure["status"] == "invalid_input"
    assert "checksum mismatch" in failure["error"]
    assert not (other / "11.json").exists()
