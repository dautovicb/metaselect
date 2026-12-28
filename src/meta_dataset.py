"""Match each model's score with the dataset it trained on."""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import pandas as pd

from .benchmark import ALGORITHMS, ROOT
from .benchmark.metadata import configuration_name, digest
from .benchmark.results import IDENTITY
from .meta_features import FEATURE_COLUMNS

DATA_DIR = ROOT / "data"
SPLIT = ["task_id", "split_id"]
TARGET_COLUMN = "macro_f1"


def load_published_table(directory):
    """Only the verified benchmark table can combine several batches."""
    snapshot = (directory / "meta_dataset.csv").read_bytes()
    if digest(snapshot) != (directory / "meta_dataset.sha256").read_text().strip():
        raise ValueError("The published meta-dataset has changed")
    return pd.read_csv(BytesIO(snapshot))


def check_time(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Run times must be finite and at least zero")


def check_outcome(row):
    # even when training stops early, we know how long the whole attempt took.
    check_time(row["elapsed_seconds"])
    score = row[TARGET_COLUMN]
    if row["status"] == "ok":
        check_time(row["fit_seconds"])
        check_time(row["prediction_seconds"])
        if not 0 <= score <= 1:
            raise ValueError("Successful runs need a score between zero and one")
        if pd.isna(row["prediction_file"]):
            raise ValueError("Missing prediction file name")
        return

    if pd.isna(row["error"]):
        raise ValueError("Failed runs need a reason")
    if pd.notna(score):
        raise ValueError("Failed runs must have an empty score")
    if pd.notna(row["fit_seconds"]) or pd.notna(row["prediction_seconds"]):
        raise ValueError("Failed runs must have empty fit and prediction times")


def check_run(row, metadata):
    batch = metadata["batch_id"]
    if row["batch_id"] != batch:
        raise ValueError("Results belong to a different batch")
    if row["session_id"] not in metadata["sessions"]:
        raise ValueError("Unknown benchmark session")
    name = configuration_name(row, row["algorithm"], batch)
    if row["configuration"] != name or name not in metadata["configurations"]:
        raise ValueError(f"Unexpected configuration for task {row['task_id']}")
    check_outcome(row)


def validate_meta_dataset(table, metadata, tasks):
    # start with the expected tasks so we also catch a task missing all five results.
    for task in tasks:
        runs = table[table.task_id == task]
        if len(runs) != len(ALGORITHMS) or set(runs.algorithm) != set(ALGORITHMS):
            raise ValueError(f"Expected one result per algorithm for task {task}")

    if table.dataset_group_id.isna().any() or table.status.isna().any():
        raise ValueError("Missing dataset group or outcome")
    if table.run_id.isna().any() or not table.run_id.is_unique:
        raise ValueError("Missing or duplicate run ID")

    hashes = metadata["experiment"]["collection_sha256"]
    for name in ("dataset_summary.csv", "splits.csv"):
        if digest((DATA_DIR / name).read_bytes()) != hashes[name]:
            raise ValueError(f"Batch used a different collection file: {name}")

    splits = pd.read_csv(DATA_DIR / "splits.csv").set_index("task_id").split_sha256
    for row in table.to_dict("records"):
        check_run(row, metadata)
        if hashes[row["split_file"]] != splits[row["task_id"]]:
            raise ValueError(f"Unexpected split for task {row['task_id']}")


def build_meta_dataset(batch):
    metadata = json.loads((batch / "metadata.json").read_text())
    results = pd.read_csv(batch / "results.csv", dtype={"model_seed": "Int64"})
    tasks = pd.read_csv(DATA_DIR / "dataset_summary.csv").task_id
    if not results.task_id.isin(tasks).all():
        raise ValueError("Unexpected task outside the collection")

    table = attach_features(results, DATA_DIR)
    validate_meta_dataset(table, metadata, tasks)

    return compact_table(table)


def attach_features(results, directory):
    keys = list(IDENTITY)
    columns = keys + ["dataset_name", "dataset_group_id", "total_n_classes"]
    inventory = pd.read_csv(directory / "benchmark_inventory.csv", usecols=columns)
    features = pd.read_csv(directory / "meta_features.csv", usecols=SPLIT + FEATURE_COLUMNS)

    # all five models share one dataset and one description of its training rows.
    table = results.merge(inventory, on=keys, validate="many_to_one")
    table = table.merge(features, on=SPLIT, validate="many_to_one")
    if len(table) != len(results):
        raise ValueError("A result has no matching inventory or feature row")
    return table


def compact_table(table):
    # keep the detailed logs in results.csv. the class count here includes test rows.
    return table.drop(columns=[
        "total_n_classes", "traceback", "training_labels", "test_counts",
        "absent_classes", "prediction_file",
    ])


def summarize_results(table):
    # the same missing feature appears once per model. count it once per task.
    tasks = table.drop_duplicates("task_id")
    missing = tasks[FEATURE_COLUMNS].isna().sum()
    print("Dataset groups", tasks.dataset_group_id.nunique())
    print("Missing features by split", missing[missing > 0].to_dict())
    print("Outcomes by algorithm")
    print(pd.crosstab(table.algorithm, table.status))

    # each task has one split. compare models only where all five have a score.
    scores = table.pivot(index="task_id", columns="algorithm", values=TARGET_COLUMN)
    complete = scores.dropna()
    eligible = tasks[tasks.task_id.isin(complete.index)]
    print("Splits excluded from comparisons", len(tasks) - len(complete))
    print("Eligible tasks", len(complete))
    print("Eligible groups", eligible.dataset_group_id.nunique())

    # two models can share first place. give both a win.
    best = complete.max(axis=1)
    summary = complete.describe().transpose()
    for model in ALGORITHMS:
        summary.loc[model, "wins"] = (complete[model] == best).sum()
    print("Macro-F1 on complete splits, including tied wins")
    print(summary.to_string())

    # include timeouts here because they still used the full time limit.
    times = ["fit_seconds", "prediction_seconds", "elapsed_seconds"]
    print("Mean seconds per algorithm")
    print(table.groupby("algorithm")[times].mean().to_string())
    print("Total seconds across all runs", table.elapsed_seconds.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="folder with results.csv and metadata.json")
    args = parser.parse_args()
    table = build_meta_dataset(args.batch)
    table.to_csv(args.batch / "meta_dataset.csv", index=False)
    summarize_results(table)


if __name__ == "__main__":
    main()
