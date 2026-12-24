"""Coordinate the benchmark in task order, then in protocol algorithm order."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from . import ALGORITHMS, ROOT, execution
from .metadata import configuration_name, digest, start_session
from .results import load_results, report, save_outcome, write_atomic


def prepare(directory, collection, row, expected, cache_dir, archive=None):
    start = monotonic()
    try:
        source = collection / row["split_file"]
        if archive is not None and archive.exists():
            source = archive
        if archive is None or source.exists():
            data = source.read_bytes()
            if digest(data) != expected:
                raise ValueError("Saved split checksum mismatch")
            (directory / "split").write_bytes(data)
    except (OSError, ValueError) as exc:
        return dict(status="invalid_input", stage="split", error_type=type(exc).__name__,
                    error=str(exc), elapsed_seconds=monotonic() - start)
    result = execution.run_worker(
        directory, dict(row=row, cache=str(cache_dir), split_sha256=expected),
        execution.PREPARATION_TIMEOUT_SECONDS
    )
    if archive is not None and result["status"] == "ok" and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(archive, (directory / "split").read_text())
    if result["status"] == "timeout":
        # The protocol reserves "timeout" for a candidate that exhausted its own budget.
        result["status"] = "invalid_input"
        result["error"] = "Task preparation timed out. " + result["error"]
    return result


def evaluate_algorithm(directory, prepared, row, name, config, timeout):
    """A task that failed to load gets one explicit failure per candidate."""
    if prepared["status"] != "ok":
        return prepared

    job = dict(row=row, algorithm=name, config=config)
    outcome = execution.run_worker(directory, job, timeout)
    outcome["warnings"] = prepared["warnings"] + outcome.get("warnings", [])
    return outcome


def run(collection: Path, output: Path, tasks: list[int] | None, algorithms: list[str],
        configs: dict, timeout: int = 1800, *, cache_dir: Path | None = None) -> Path:
    """Run the requested tasks and return the directory containing their results."""
    cache_dir = Path(cache_dir or ROOT / "data/cache/openml").resolve()
    with (collection / "dataset_summary.csv").open(encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["task_id"]))
    if tasks:
        missing = set(tasks) - {int(row["task_id"]) for row in rows}
        if missing:
            raise ValueError(f"Unknown task IDs: {sorted(missing)}")
    selected = [row for row in rows if not tasks or int(row["task_id"]) in tasks]

    folder, session, hashes = start_session(
        collection, output, rows, selected, tasks, algorithms, configs, timeout, cache_dir
    )
    results = load_results(folder)
    done = {(r["task_id"], r["split_id"], r["algorithm"]) for r in results}

    for row in selected:
        pending = [name for name in ALGORITHMS if name in algorithms
                   and (row["task_id"], row["split_id"], name) not in done]
        if not pending:
            continue

        # Prepare the original rows once. Each model reads the same local snapshot.
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            archive = folder / row["split_file"] if "decisions.csv" in hashes else None
            prepared = prepare(directory, collection, row, hashes[row["split_file"]], cache_dir, archive)
            for name in pending:
                key = (row["task_id"], row["split_id"], name)
                print(" ".join(key), flush=True)
                outcome = evaluate_algorithm(directory, prepared, row, name, configs.get(name, {}), timeout)
                configuration = configuration_name(row, name, folder.name)
                save_outcome(folder, results, row, name, configuration, session, outcome)
                done.add(key)
                print(outcome["status"], outcome.get("macro_f1", outcome.get("error")), flush=True)

    report(results)
    return folder
