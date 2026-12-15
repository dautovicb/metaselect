"""Pair the ten pilot datasets with their measured model scores."""

import argparse
import json
from pathlib import Path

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


def validate_meta_dataset(table, metadata):
    # the protocol uses one fixed configuration per algorithm on each split.
    for task in PILOT_TASKS:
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

    ok = table.status == "ok"
    if not table.loc[ok, TARGET_COLUMN].between(0, 1).all():
        raise ValueError("Successful runs need a score between zero and one")
    if table.loc[~ok, TARGET_COLUMN].notna().any():
        raise ValueError("Failed runs must have an empty score")


def build_meta_dataset(batch):
    metadata = json.loads((batch / "metadata.json").read_text())
    results = pd.read_csv(batch / "results.csv", dtype={"model_seed": "Int64"})
    results = results[results.task_id.isin(PILOT_TASKS)]
    keys = list(IDENTITY)
    columns = keys + ["dataset_name", "dataset_group_id", "total_n_classes"]
    inventory = pd.read_csv(DATA_DIR / "benchmark_inventory.csv", usecols=columns)
    features = pd.read_csv(DATA_DIR / "meta_features.csv", usecols=SPLIT + FEATURE_COLUMNS)

    table = results.merge(inventory, on=keys, validate="many_to_one")
    table = table.merge(features, on=SPLIT, validate="many_to_one")
    if len(table) != len(results):
        raise ValueError("A result has no matching inventory or feature row")

    validate_meta_dataset(table, metadata)
    # two collections can use the same split name for different rows.
    hashes = metadata["experiment"]["collection_sha256"]
    for name in ["dataset_summary.csv", *table.split_file.unique()]:
        # an unreadable split has no hash. only its failure records are valid.
        if hashes[name] is None and name != "dataset_summary.csv":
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
    print("Means on complete splits")
    measures = [TARGET_COLUMN, "fit_seconds", "prediction_seconds", "elapsed_seconds"]
    print(table[complete].groupby("algorithm")[measures].mean().to_string())
    print("Total seconds across all runs", table.elapsed_seconds.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="folder with results.csv and metadata.json")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "meta_dataset.csv")
    args = parser.parse_args()
    table = build_meta_dataset(args.batch)
    table.to_csv(args.output, index=False)
    summarize_results(table)


if __name__ == "__main__":
    main()
