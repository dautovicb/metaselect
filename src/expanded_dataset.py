"""Join the frozen CC18 benchmark and the disjoint TabZilla additions."""
import csv
import json
import math

import pandas as pd

from .benchmark import ALGORITHMS, ROOT
from .benchmark.metadata import digest, experiment
from .benchmark.results import FIELDS, IDENTITY
from .meta_dataset import attach_features, build_meta_dataset, check_run, compact_table
from .meta_features import FEATURE_COLUMNS

EXPANDED = ROOT / "data/tabzilla"
CC18 = ROOT / "reports/cc18"


def check_experiment(metadata, baseline):
    """Reconstruct the #27 experiment using the benchmark environment, not the importer."""
    original = baseline["experiment"]
    with (EXPANDED / "dataset_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = experiment(EXPANDED, rows, original["overrides"], original["timeout_seconds"])
    expected["versions"] = original["versions"]
    for key in ("threads", "seed", "split_seed", "preprocessing", "preparation_timeout_seconds"):
        if expected[key] != original[key]:
            raise ValueError(f"Benchmark settings differ from CC18: {key}")
    for path, checksum in original["source_sha256"].items():
        if path == "src/columns.py" or path.startswith("src/pipelines/"):
            if expected["source_sha256"].get(path) != checksum:
                raise ValueError(f"Candidate implementation differs from CC18: {path}")
    for key, value in expected.items():
        if metadata["experiment"].get(key) != value:
            raise ValueError(f"Unexpected TabZilla experiment setting: {key}")
    batch = digest(json.dumps(expected, sort_keys=True, allow_nan=False).encode())[:20]
    if metadata["batch_id"] != batch:
        raise ValueError("Batch ID does not match the TabZilla experiment")

    # New class counts can require a configuration absent from CC18. Only
    # multiclass XGBoost changes a parameter with the exact number of classes.
    templates = {(c["algorithm"], c["n_classes"] == 2): c
                 for c in baseline["configurations"].values()}
    for config in metadata["configurations"].values():
        name, count = config["algorithm"], config["n_classes"]
        template = templates[name, count == 2]
        params = dict(template["parameters"])
        if name == "xgboost" and count > 2:
            params["num_class"] = count
        if config != dict(template, n_classes=count, parameters=params):
            raise ValueError(f"Incompatible {name} parameters for {count} classes")


def verify_artifacts(batch, runs, hashes):
    """When the full Drive export is supplied, check scores against its saved predictions."""
    from sklearn.metrics import f1_score

    for split_file, group in runs.groupby("split_file"):
        path = batch / split_file
        successful = group[group.status == "ok"]
        if successful.empty and not path.exists():
            # Preparation failures, including the memory guard, may have no archive.
            continue
        data = path.read_bytes()
        if digest(data) != hashes[split_file]:
            raise ValueError(f"Split checksum mismatch: {split_file}")
        positions = json.loads(data)["test_positions"]
        reference = None
        for row in successful.to_dict("records"):
            saved = json.loads((batch / row["prediction_file"]).read_text())
            for key in (*IDENTITY, "algorithm", "run_id", "session_id", "batch_id", "configuration"):
                if str(saved[key]) != str(row[key]):
                    raise ValueError(f"Prediction {key} mismatch for {row['run_id']}")
            if saved["test_positions"] != positions or len(saved["y_true"]) != len(positions):
                raise ValueError(f"Prediction test rows differ for {row['run_id']}")
            labels = json.loads(row["training_labels"])
            if len(labels) != row["total_n_classes"] or len(set(labels)) != len(labels):
                raise ValueError(f"Unexpected training classes for {row['run_id']}")
            if reference is None:
                reference = (labels, saved["y_true"])
            elif reference != (labels, saved["y_true"]):
                raise ValueError(f"Different labels for the same split: {split_file}")
            score = f1_score(saved["y_true"], saved["y_pred"], labels=labels,
                             average="macro", zero_division=0)
            if not math.isclose(score, row["macro_f1"], abs_tol=1e-15, rel_tol=0):
                raise ValueError(f"Macro-F1 mismatch for {row['run_id']}")


def check_additions(batch, metadata, tasks):
    results = pd.read_csv(batch / "results.csv", dtype={"model_seed": "Int64"})
    if set(results) != set(FIELDS):
        raise ValueError("Expected the benchmark results.csv schema")
    if not results.task_id.isin(tasks).all() or not results.algorithm.isin(ALGORITHMS).all():
        raise ValueError("Unexpected task or algorithm outside the TabZilla additions")
    if results.duplicated(["task_id", "algorithm"]).any():
        raise ValueError("Duplicate task and algorithm")
    if not results.status.isin(["ok", "memory_limit", "timeout", "invalid_input", "error"]).all():
        raise ValueError("Missing or unknown benchmark status")

    runs = attach_features(results[list(FIELDS)], EXPANDED)
    for row in runs.to_dict("records"):
        check_run(row, metadata)
        session = metadata["sessions"][row["session_id"]]
        if (session["versions"] != metadata["experiment"]["versions"]
                or row["algorithm"] not in session["algorithms"]
                or session["tasks"] is not None and row["task_id"] not in session["tasks"]):
            raise ValueError("Result is inconsistent with its benchmark session")
        seed = None if pd.isna(row["model_seed"]) else row["model_seed"]
        expected_seed = None if row["algorithm"] == "knn" else 42
        if row["split_seed"] != 42 or seed != expected_seed:
            raise ValueError("Unexpected split or model seed")
        config = metadata["configurations"][row["configuration"]]
        if config["algorithm"] != row["algorithm"] or config["n_classes"] != row["total_n_classes"]:
            raise ValueError("Configuration does not match the task")
        if row["status"] == "ok":
            expected_file = f"predictions/{row['run_id']}.json"
            if "/" in str(row["run_id"]) or row["prediction_file"] != expected_file:
                raise ValueError("Unexpected prediction file")
        elif pd.notna(row["prediction_file"]):
            raise ValueError("Failed runs cannot have predictions")

    if (batch / "splits").exists() or (batch / "predictions").exists():
        verify_artifacts(batch, runs, metadata["experiment"]["collection_sha256"])
    else:
        print("Metadata and results only. Prediction files were not verified.")
    return compact_table(runs)


def build_expanded_dataset(batch, *, check_only=False):
    baseline = json.loads((CC18 / "metadata.json").read_text())
    metadata = json.loads((batch / "metadata.json").read_text())
    check_experiment(metadata, baseline)
    original = build_meta_dataset(CC18)
    ledger = pd.read_csv(EXPANDED / "decisions.csv")
    reused = set(ledger.loc[ledger.decision == "reused", "task_id"])
    added = set(ledger.loc[ledger.decision == "added", "task_id"])
    if not ledger.task_id.is_unique or reused != set(original.task_id):
        raise ValueError("CC18 tasks do not match the reuse ledger")
    hashes = baseline["experiment"]["collection_sha256"]
    for row in original.drop_duplicates("task_id").itertuples():
        if hashes[row.split_file] != metadata["experiment"]["collection_sha256"][row.split_file]:
            raise ValueError(f"Changed CC18 split for task {row.task_id}")

    # Rejoin the original measurements to the expanded family map. The original
    # features must match exactly even where a previously isolated task gains relatives.
    measurements = original.drop(columns=["dataset_name", "dataset_group_id", *FEATURE_COLUMNS])
    reused_rows = attach_features(measurements, EXPANDED).drop(columns="total_n_classes")
    if not original[FEATURE_COLUMNS].equals(reused_rows[FEATURE_COLUMNS]):
        raise ValueError("Reused CC18 features changed")
    new = check_additions(batch, metadata, added)
    table = pd.concat([reused_rows, new], ignore_index=True)
    if table.run_id.isna().any() or not table.run_id.is_unique:
        raise ValueError("Missing or duplicate run ID")
    if table.dataset_group_id.isna().any():
        raise ValueError("Missing expanded dataset group")
    total = len(added) * len(ALGORITHMS)
    print(f"TabZilla additions: {len(new)}/{total} outcomes, {total - len(new)} pending")
    print(pd.crosstab(new.algorithm, new.status))
    if check_only:
        return
    if len(new) != total:
        raise ValueError("Incomplete TabZilla batch. Resume the benchmark before publishing.")
    order = {name: i for i, name in enumerate(ALGORITHMS)}
    return (table.assign(_order=table.algorithm.map(order))
            .sort_values(["task_id", "_order"], ignore_index=True).drop(columns="_order"))
