"""Exercise the training notebook without Colab or a Drive mount."""
import json
import sys
from types import SimpleNamespace

import pytest

from src.benchmark import ALGORITHMS, ROOT


@pytest.fixture
def cells():
    notebook = json.loads((ROOT / "notebooks/benchmark.ipynb").read_text())
    code = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    for name, source in code.items():
        compile(source, name, "exec")
    return code


@pytest.mark.parametrize("tasks,count,flags", [
    ("[3]", 1, ["--tasks", "3"]),
    ("None", 168, ["--all"]),
])
def test_benchmark_command(cells, tmp_path, tasks, count, flags):
    env = dict(data_dir=ROOT / "data", python="python", cache=tmp_path / "cache", output=tmp_path)
    exec(cells["select"].replace("tasks = [3]", f"tasks = {tasks}"), env)
    exec(cells["train"].split("with subprocess.Popen")[0], env)
    assert len(env["selected"]) == count
    assert tuple(env["algorithms"]) == ALGORITHMS
    assert env["command"] == [
        "python", "-u", "-m", "src.benchmark", *flags,
        "--cache-dir", str(env["cache"]), "--output", str(tmp_path),
    ]


def test_incomplete_batch_skips_evaluation(cells, tmp_path):
    env = dict(batch=tmp_path, results=[1] * 5, eligible=range(168), algorithms=ALGORITHMS)
    exec(cells["evaluate"], env)
    exec(cells["export"], env)
    assert not list(tmp_path.iterdir())


def test_landmark_cell_reuses_drive_checkpoint(cells, tmp_path, monkeypatch):
    from src import landmark_features

    extract = cells["landmark-extract"]
    exec(extract, {})  # The optional cell is disabled by default.

    calls = []
    cache = tmp_path / "openml"
    output = tmp_path / "results"

    def benchmark_features(directory, cache_dir, *, retry_failed):
        assert cache_dir == str(cache)
        assert directory == str(output / "landmarking" / "test-commit")
        directory = env["landmark_dir"]
        for name in ("dataset_summary.csv", "splits.csv"):
            assert (directory / name).read_bytes() == (ROOT / "data" / name).read_bytes()
        checkpoint = directory / "cache" / "landmark_checkpoint.json"
        calls.append((checkpoint.exists(), retry_failed))
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_text("[]")
        return 168, 18

    def run(command, *, cwd, check):
        assert command[:3] == ["python", "-u", "-c"]
        assert cwd == ROOT and check
        assert command[4] == str(output / "landmarking" / "test-commit")
        monkeypatch.setattr(sys, "argv", ["-c", *command[4:]])
        exec(command[3], {})

    monkeypatch.setattr(landmark_features, "benchmark_features", benchmark_features)
    env = dict(data_dir=ROOT / "data", python="python", project=ROOT, cache=cache,
               results_root=output, commit="test-commit", subprocess=SimpleNamespace(run=run))
    enabled = extract.replace("extract_landmarks = False", "extract_landmarks = True")
    exec(enabled, env)
    exec(enabled, env)
    exec(enabled.replace("retry_failed_landmarks = False", "retry_failed_landmarks = True"), env)
    assert calls == [(False, False), (True, False), (True, True)]
