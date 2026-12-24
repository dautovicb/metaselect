"""Exercise the Colab selection and command without a network or Drive mount."""
import json

import pytest

from src.benchmark import ALGORITHMS, ROOT


def cells():
    notebook = json.loads((ROOT / "notebooks/benchmark_colab.ipynb").read_text())
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


@pytest.mark.parametrize("collection,tasks,count", [
    ("tabzilla", "[59, 39, 35, 25, 24]", 5), ("tabzilla", "None", 96), ("cc18", "None", 72),
])
def test_colab_selection_and_command(tmp_path, collection, tasks, count):
    notebook = cells()
    for code in notebook.values():
        compile(code, "benchmark_colab.ipynb", "exec")
    selection = notebook["benchmark-5"].replace('collection = "tabzilla"', f'collection = "{collection}"')
    selection = selection.replace("tasks = [59, 39, 35, 25, 24]", f"tasks = {tasks}")
    env = dict(project=ROOT, results_root=tmp_path, cache=tmp_path, work=tmp_path,
               python="python", json=json)
    exec(selection, env)
    exec(notebook["train"].split("with subprocess.Popen")[0], env)
    selected = env["selected"]
    command = env["command"]
    assert len(set(selected)) == count
    assert command[command.index("--tasks") + 1:command.index("--algorithms")] == list(map(str, selected))
    assert tuple(env["algorithms"]) == ALGORITHMS
    assert "--all" not in command
    if collection == "tabzilla":
        assert env["output"] == tmp_path / "tabzilla"
        assert env["data_dir"] == ROOT / "data/tabzilla"
        original = json.loads((ROOT / "data/processed/run_metadata.json").read_text())
        assert set(selected).isdisjoint(original["suite_task_ids"])
    else:
        assert env["data_dir"] == ROOT / "data/processed"
        assert env["output"] == tmp_path


def test_colab_rejects_reused_or_excluded_tasks(tmp_path):
    code = cells()["benchmark-5"].replace("[59, 39, 35, 25, 24]", "[3, 7, 3952]")
    with pytest.raises(ValueError, match="eligible"):
        exec(code, dict(project=ROOT, results_root=tmp_path))
