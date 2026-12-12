"""Save each outcome immediately and read completed pairs when resuming."""
from collections import Counter
import csv
import io
import json
import sys
import uuid

from . import ALGORITHMS

IDENTITY = ("task_id", "dataset_id", "dataset_version", "split_id", "split_file")
FIELDS = (*IDENTITY, "batch_id", "session_id", "run_id", "algorithm", "configuration",
          "split_seed", "model_seed", "macro_f1", "fit_seconds", "prediction_seconds",
          "elapsed_seconds", "status", "stage", "error_type", "error", "traceback",
          "warnings", "training_labels", "test_counts", "absent_classes", "prediction_file")


def write_atomic(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(path)


def save_json(path, data):
    write_atomic(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_results(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                         for key, value in row.items()})
    write_atomic(path, buffer.getvalue())


def load_results(folder):
    path = folder / "results.csv"
    results = []
    if path.exists():
        # A long warning log or traceback can exceed the default CSV field limit.
        csv.field_size_limit(sys.maxsize)
        with path.open(encoding="utf-8", newline="") as stream:
            results = list(csv.DictReader(stream))
    return results


def save_outcome(folder, results, row, name, configuration, session, outcome):
    """Publish predictions first so every saved success has a verification file."""
    batch = folder.name
    path = folder / "results.csv"
    outcome = outcome.copy()
    record = {k: row[k] for k in IDENTITY}
    record.update(batch_id=batch, session_id=session, run_id=uuid.uuid4().hex,
                  algorithm=name, configuration=configuration, split_seed=42,
                  model_seed=None if name == "knn" else 42)
    predictions = outcome.pop("predictions", None)
    if predictions is not None:
        record["prediction_file"] = f"predictions/{record['run_id']}.json"
        save_json(folder / record["prediction_file"], {**record, **predictions})
    record.update(outcome)
    results.append(record)
    save_results(path, results)


def report(results):
    successes = Counter((r["task_id"], r["split_id"]) for r in results if r["status"] == "ok")
    splits = {(r["task_id"], r["split_id"]) for r in results}
    failures = Counter((r["algorithm"], r["status"]) for r in results if r["status"] != "ok")
    for (name, status), count in sorted(failures.items()):
        print(f"{name} {status}: {count}")
    excluded = sum(successes[key] != len(ALGORITHMS) for key in splits)
    print(f"Splits excluded from five-way comparisons: {excluded}/{len(splits)}")
