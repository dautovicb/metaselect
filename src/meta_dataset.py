"""Pair training features with measured model scores for CC18 or the pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import ALGORITHMS, ROOT
from .benchmark.metadata import configuration_name, digest
from .benchmark.results import IDENTITY
from .meta_features import FEATURE_COLUMNS

DATA_DIR = ROOT / "data/processed"

# the collection grew to 72 tasks. keep the original pilot fixed.
PILOT_TASKS = [3, 6, 11, 12, 14, 15, 16, 18, 22, 23]
SPLIT = ["task_id", "split_id"]
INPUT_COLUMNS = FEATURE_COLUMNS + ["algorithm"]
TARGET_COLUMN = "macro_f1"


def training_data(table):
    """Return inputs and measured scores for performance prediction."""
    # a failed run has no score. treating it as zero would teach the wrong answer.
    successful = table[table.status == "ok"]
    return successful[INPUT_COLUMNS], successful[TARGET_COLUMN]


def validate_meta_dataset(table, metadata, tasks):
    # the protocol uses one fixed configuration per algorithm on each split.
    for task in tasks:
        names = table.loc[table.task_id == task, "algorithm"]
        if len(names) != len(ALGORITHMS) or set(names) != set(ALGORITHMS):
            raise ValueError(f"Expected one result per algorithm for task {task}")

    if table.dataset_group_id.isna().any() or table.status.isna().any():
        raise ValueError("Missing dataset group or outcome")

    batch = metadata["batch_id"]
    if not table.batch_id.eq(batch).all():
        raise ValueError("Results belong to a different batch")
    for row in table.to_dict("records"):
        name = configuration_name(row, row["algorithm"], batch)
        if row["configuration"] != name or name not in metadata["configurations"]:
            raise ValueError(f"Unexpected configuration for task {row['task_id']}")

    if table.run_id.isna().any() or not table.run_id.is_unique:
        raise ValueError("Missing or duplicate run ID")
    if not table.session_id.isin(metadata["sessions"]).all():
        raise ValueError("Unknown benchmark session")

    ok = table.status == "ok"
    times = table[["fit_seconds", "prediction_seconds"]]
    if not np.isfinite(times[ok]).all().all() or (times[ok] < 0).any().any():
        raise ValueError("Successful runs need valid fit and prediction times")
    if not np.isfinite(table.elapsed_seconds).all() or (table.elapsed_seconds < 0).any():
        raise ValueError("Invalid elapsed time")
    if table.loc[ok, "prediction_file"].isna().any():
        raise ValueError("Missing prediction file name")
    if times[~ok].notna().any().any() or table.loc[~ok, "error"].isna().any():
        raise ValueError("Failed runs need a reason and empty phase times")
    if not table.loc[ok, TARGET_COLUMN].between(0, 1).all():
        raise ValueError("Successful runs need a score between zero and one")
    if table.loc[~ok, TARGET_COLUMN].notna().any():
        raise ValueError("Failed runs must have an empty score")


def build_meta_dataset(batch, *, pilot=False):
    metadata = json.loads((batch / "metadata.json").read_text())
    results = pd.read_csv(batch / "results.csv", dtype={"model_seed": "Int64"})
    if pilot:
        tasks = PILOT_TASKS
        results = results[results.task_id.isin(tasks)]
    else:
        tasks = json.loads((DATA_DIR / "run_metadata.json").read_text())["suite_task_ids"]
        if not results.task_id.isin(tasks).all():
            raise ValueError("Unexpected task outside the suite")

    keys = list(IDENTITY)
    columns = keys + ["dataset_name", "dataset_group_id", "total_n_classes"]
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv", usecols=columns)
    features = pd.read_csv(DATA_DIR / "meta_features.csv", usecols=SPLIT + FEATURE_COLUMNS)

    table = results.merge(inventory, on=keys, validate="many_to_one")
    table = table.merge(features, on=SPLIT, validate="many_to_one")
    if len(table) != len(results):
        raise ValueError("A result has no matching inventory or feature row")

    validate_meta_dataset(table, metadata, tasks)
    # two collections can use the same split name for different rows.
    hashes = metadata["experiment"]["collection_sha256"]
    for name in ["dataset_summary.csv", "run_metadata.json", *table.split_file.unique()]:
        # an unreadable split has no hash. only its failure records are valid.
        if hashes[name] is None and name in table.split_file.values:
            rows = table[table.split_file == name]
            if (rows.status == "invalid_input").all() and (rows.stage == "split").all():
                continue
        if digest((DATA_DIR / name).read_bytes()) != hashes[name]:
            raise ValueError(f"Batch used a different collection file: {name}")

    return table.drop(columns=["total_n_classes", "traceback", "training_labels",
                               "test_counts", "absent_classes", "prediction_file"])


def summarize_results(table):
    # only compare algorithms when all five have a measured score.
    complete = table.groupby(SPLIT).macro_f1.transform("count") == len(ALGORITHMS)
    datasets = table.drop_duplicates(SPLIT)
    missing = datasets[FEATURE_COLUMNS].isna().sum()
    print("Dataset groups", datasets.dataset_group_id.nunique())
    print("Missing features by split", missing[missing > 0].to_dict())
    print("Outcomes by algorithm")
    print(pd.crosstab(table.algorithm, table.status))
    print("Splits excluded from comparisons", len(table[~complete].drop_duplicates(SPLIT)))
    eligible = table[complete]
    print("Eligible tasks", eligible.task_id.nunique())
    print("Eligible groups", eligible.dataset_group_id.nunique())
    # equal scores share first place. count each tied winner once.
    best = eligible.groupby(SPLIT).macro_f1.transform("max")
    scores = eligible.groupby("algorithm").macro_f1.describe()
    scores["wins"] = eligible[eligible.macro_f1 == best].algorithm.value_counts()
    print("Macro-F1 on complete splits, including tied wins")
    print(scores.fillna({"wins": 0}).to_string())
    print("Mean seconds per algorithm")
    times = ["fit_seconds", "prediction_seconds", "elapsed_seconds"]
    print(table.groupby("algorithm")[times].mean().to_string())
    print("Total seconds across all runs", table.elapsed_seconds.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="folder with results.csv and metadata.json")
    parser.add_argument("--pilot", action="store_true", help="only the original ten tasks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = build_meta_dataset(args.batch, pilot=args.pilot)
    folder = ROOT / "reports/pilot" if args.pilot else DATA_DIR
    table.to_csv(args.output or folder / "meta_dataset.csv", index=False)
    summarize_results(table)


if __name__ == "__main__":
    main()
