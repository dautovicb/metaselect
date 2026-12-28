"""Exercise the training notebook without Colab or a Drive mount."""
import json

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
