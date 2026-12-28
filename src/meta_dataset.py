"""Match each model's score with the dataset it trained on."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from .benchmark import ALGORITHMS, ROOT
from .benchmark.metadata import configuration_name, digest
from .benchmark.results import IDENTITY, write_atomic
from .meta_features import FEATURE_COLUMNS

DATA_DIR = ROOT / "data/processed"
# a larger collection should still give us the same ten pilot tasks.
PILOT_TASKS = [3, 6, 11, 12, 14, 15, 16, 18, 22, 23]
SPLIT = ["task_id", "split_id"]
# only use facts we know before training. the time and score come later.
INPUT_COLUMNS = FEATURE_COLUMNS + ["algorithm"]
TARGET_COLUMN = "macro_f1"


def training_data(table):
    # a timeout tells us how long we waited. using zero would invent a score.
    successful = table[table.status == "ok"]
    return successful[INPUT_COLUMNS], successful[TARGET_COLUMN]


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
    files = {"dataset_summary.csv", "run_metadata.json"}
    for row in table.to_dict("records"):
        # a resumed run can have a new session, but it must use the same settings.
        check_run(row, metadata)

        # if the runner could not read the split, it could only record a split error.
        split = row["split_file"]
        if hashes[split] is not None:
            files.add(split)
        elif row["status"] != "invalid_input" or row["stage"] != "split":
            raise ValueError(f"Batch used a different collection file: {split}")

    # a file with the same name can put different rows in the test set.
    for name in files:
        if digest((DATA_DIR / name).read_bytes()) != hashes[name]:
            raise ValueError(f"Batch used a different collection file: {name}")


def build_meta_dataset(batch, *, pilot=False):
    metadata = json.loads((batch / "metadata.json").read_text())
    results = pd.read_csv(batch / "results.csv", dtype={"model_seed": "Int64"})
    if pilot:
        tasks = PILOT_TASKS
        results = results[results.task_id.isin(tasks)]
    else:
        collection = json.loads((DATA_DIR / "run_metadata.json").read_text())
        tasks = collection["suite_task_ids"]
        if not results.task_id.isin(tasks).all():
            raise ValueError("Unexpected task outside the suite")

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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expanded", action="store_true", help="combine a full additions batch with CC18")
    mode.add_argument("--check-additions", action="store_true", help="validate available additions without writing")
    mode.add_argument("--pilot", action="store_true", help="only the original ten tasks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.expanded or args.check_additions:
        from .expanded_dataset import EXPANDED, build_expanded_dataset

        if args.check_additions and args.output:
            parser.error("--check-additions never writes an output")
        output = args.output or EXPANDED / "meta_dataset.csv"
        if output.resolve() in {DATA_DIR / "meta_dataset.csv", ROOT / "reports/pilot/meta_dataset.csv"}:
            parser.error("Choose an output separate from the original tables")
        try:
            table = build_expanded_dataset(args.batch, check_only=args.check_additions)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        if args.check_additions:
            return
        write_atomic(output, table.to_csv(index=False))
        summarize_results(table)
        return

    table = build_meta_dataset(args.batch, pilot=args.pilot)
    # rebuilding the pilot should never overwrite the full table.
    folder = ROOT / "reports/pilot" if args.pilot else DATA_DIR
    table.to_csv(args.output or folder / "meta_dataset.csv", index=False)
    summarize_results(table)


if __name__ == "__main__":
    main()
