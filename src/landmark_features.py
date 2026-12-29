"""Validation scores of inexpensive classifiers on benchmark training rows."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from .columns import split_columns
from .pipelines.preprocessing import category_tokens, preprocessing

SEED = 42
MAX_ROWS = 2_000
N_FOLDS = 3
MAX_MEMORY_BYTES = 256 * 1024**2
LANDMARKERS = {
    "landmark_decision_stump": partial(DecisionTreeClassifier, max_depth=1, random_state=SEED),
    "landmark_shallow_tree": partial(DecisionTreeClassifier, max_depth=3, random_state=SEED),
    "landmark_1nn": partial(KNeighborsClassifier, n_neighbors=1),
    "landmark_naive_bayes": GaussianNB,
    "landmark_lda": LinearDiscriminantAnalysis,
}
LANDMARK_COLUMNS = list(LANDMARKERS)


def _sample_positions(labels):
    """Sample without replacement, reserving one row per class for each fold."""
    counts = np.bincount(labels)
    if len(counts) < 2:
        raise ValueError("Landmarking requires at least two classes")
    if counts.min() < N_FOLDS:
        raise ValueError(f"Three-fold landmarking requires at least {N_FOLDS} rows per class; "
                         f"the smallest class has {counts.min()}")
    if len(labels) <= MAX_ROWS:
        return np.arange(len(labels))

    reserved = N_FOLDS * len(counts)
    if reserved > MAX_ROWS:
        raise ValueError(f"Cannot retain {N_FOLDS} rows for each of {len(counts)} classes "
                         f"within the {MAX_ROWS}-row sample")

    # Allocate the remaining slots in proportion to the remaining class sizes.
    available = counts - N_FOLDS
    extra, remainders = np.divmod(available * (MAX_ROWS - reserved), available.sum())
    leftover = MAX_ROWS - reserved - extra.sum()
    extra[np.argsort(-remainders, kind="stable")[:leftover]] += 1

    rng = np.random.default_rng(SEED)
    groups = np.split(np.argsort(labels, kind="stable"), counts.cumsum()[:-1])
    return np.sort(np.concatenate([
        rng.choice(group, size=size, replace=False)
        for group, size in zip(groups, N_FOLDS + extra, strict=True)
    ]))


def _sample_and_folds(labels):
    positions = _sample_positions(labels)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(positions, labels[positions]))
    return positions, folds


def _dense_bytes(name, train_rows, validation_rows, width, classes):
    # Budget for dense float64 preprocessing outputs and intermediate copies.
    cells = 3 * (train_rows + validation_rows) * width
    if name == "landmark_1nn":
        # Allow for pairwise distance work even when the implementation batches it.
        cells += train_rows * validation_rows
    elif name == "landmark_naive_bayes":
        cells += 4 * classes * width + validation_rows * classes
    elif name == "landmark_lda":
        # Centered/scaled data, thin SVD factors and workspace, and class projections.
        rank = min(train_rows, width)
        cells += 4 * train_rows * width + (train_rows + 3 * width) * rank
        cells += 6 * rank**2 + 4 * classes * (width + rank)
    return 8 * cells


def _fold_score(name, estimator, X, labels, fit, validation, classes, categorical_columns):
    X_fit = X.iloc[fit]
    model = make_pipeline(
        preprocessing(X_fit, categorical_columns, scale=name == "landmark_1nn"),
        estimator(),
    )
    # GaussianNB can otherwise take argmax over NaN likelihoods on constant data.
    errors = dict(divide="raise", invalid="raise", over="raise") if name == "landmark_naive_bayes" else {}
    with np.errstate(**errors):
        model.fit(X_fit, labels[fit])
        predicted = model.predict(X.iloc[validation])
    return f1_score(labels[validation], predicted, labels=classes,
                    average="macro", zero_division=0)


def extract_landmark_features(X_train, y_train, *, categorical_columns=None,
                              max_memory_bytes=MAX_MEMORY_BYTES):
    """Return scores and separate timings and failure reasons.

    Use all rows up to the cap. For larger inputs, reserve three rows per
    class, then distribute remaining slots proportionally to the remaining
    class sizes. This gives rare classes more representation than a strictly
    proportional sample when needed for three-fold validation.

    The per-model, per-fold memory budget defaults to 256 MiB and estimates
    dense preprocessing and estimator allocations. It is a preflight check,
    not a process RAM limit. Total time includes sampling and memory checks.
    Model times cover attempted folds, including failed fits.
    """
    start = perf_counter()
    if not isinstance(X_train, pd.DataFrame) or not isinstance(y_train, pd.Series):
        raise TypeError("Expected a pandas DataFrame and Series")
    if not X_train.index.equals(y_train.index):
        raise ValueError("X and y must have identical row indices")
    if y_train.isna().any():
        raise ValueError("Missing target labels are unsupported")
    if max_memory_bytes <= 0:
        raise ValueError("max_memory_bytes must be positive")

    labels, classes = pd.factorize(y_train)
    features = dict.fromkeys(LANDMARK_COLUMNS, np.nan)
    seconds = dict.fromkeys(LANDMARK_COLUMNS, 0.0)
    failures = {}
    try:
        positions, folds = _sample_and_folds(labels)
    except ValueError as exc:
        failures = dict.fromkeys(LANDMARK_COLUMNS, str(exc))
        return features, dict(elapsed_seconds=perf_counter() - start,
                              model_seconds=seconds, failures=failures)

    try:
        X, labels = X_train.iloc[positions], labels[positions]
        numeric, categorical = split_columns(X, categorical_columns)
        prepared_folds = []
        for fit, validation in folds:
            # Count training categories one column at a time without encoding a matrix.
            width = len(numeric) + sum(
                category_tokens(X.iloc[fit, [column]]).iloc[:, 0].nunique()
                for column in categorical
            )
            prepared_folds.append((fit, validation, width))
    except Exception as exc:
        reason = f"Preprocessing preparation: {type(exc).__name__}: {exc}"
        return features, dict(elapsed_seconds=perf_counter() - start, model_seconds=seconds,
                              failures=dict.fromkeys(LANDMARK_COLUMNS, reason))

    class_codes = np.arange(len(classes))
    for name, estimator in LANDMARKERS.items():
        model_start = perf_counter()
        scores = []
        try:
            for fold, (fit, validation, width) in enumerate(prepared_folds, start=1):
                required = _dense_bytes(name, len(fit), len(validation), width, len(classes))
                if required > max_memory_bytes:
                    raise MemoryError(f"estimated {required:,} bytes for {width:,} encoded columns "
                                      f"exceeds the {max_memory_bytes:,}-byte budget")
                scores.append(
                    _fold_score(name, estimator, X, labels, fit, validation,
                                class_codes, categorical_columns)
                )
            features[name] = float(np.mean(scores))
        except Exception as exc:
            failures[name] = f"Fold {fold}: {type(exc).__name__}: {exc}"
        finally:
            seconds[name] = perf_counter() - model_start

    return features, dict(elapsed_seconds=perf_counter() - start,
                          model_seconds=seconds, failures=failures)


def _extract_task(directory, cache, row, expected_hash, max_memory_bytes):
    from .benchmark.metadata import digest
    from .datasets import load_saved_task, partitions, split_dataset
    from .datasets.splits import split_bytes

    path = directory / row["split_file"]
    data = path.read_bytes() if path.exists() else None
    if data is not None and digest(data) != expected_hash:
        raise ValueError(f"Split checksum mismatch for {path}")
    X, y = load_saved_task(row, cache)
    if data is None:
        data = split_bytes(row["task_id"], row["dataset_id"], *split_dataset(X, y))
        if digest(data) != expected_hash:
            raise ValueError(f"Reconstructed split checksum mismatch for {path}")
    train, _ = partitions(row, json.loads(data))
    return extract_landmark_features(
        X.iloc[train], y.iloc[train], categorical_columns=json.loads(row["categorical_columns"]),
        max_memory_bytes=max_memory_bytes,
    )


def _publish(directory, records):
    from .benchmark.results import save_json, write_atomic

    rows = list(records.values())
    ids = ["task_id", "split_id"]
    features = pd.DataFrame(
        [{**{key: row[key] for key in ids}, **row["features"]} for row in rows],
        columns=ids + LANDMARK_COLUMNS,
    )
    write_atomic(directory / "landmark_features.csv", features.to_csv(index=False, lineterminator="\n"))
    save_json(directory / "landmark_diagnostics.json", [
        {**{key: row[key] for key in ids}, **row["diagnostics"]} for row in rows
    ])


def benchmark_features(directory, cache, *, retry_failed=False, max_memory_bytes=MAX_MEMORY_BYTES):
    """Extract benchmark landmarks and persist each completed task before moving on."""
    from .benchmark.results import save_json

    if max_memory_bytes <= 0:
        raise ValueError("max_memory_bytes must be positive")
    directory = Path(directory)
    with (directory / "dataset_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ledger = pd.read_csv(directory / "splits.csv").set_index("task_id")
    if not ledger.index.is_unique:
        raise ValueError("Duplicate task in splits.csv")
    keys = [(int(row["task_id"]), row["split_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate task and split in dataset_summary.csv")
    hashes = [ledger.at[task_id, "split_sha256"] for task_id, _ in keys]

    # Both published files can be regenerated if interrupted between writes.
    checkpoint = directory / "cache" / "landmark_checkpoint.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if checkpoint.exists():
        saved = {(row["task_id"], row["split_id"]): row
                 for row in json.loads(checkpoint.read_text(encoding="utf-8"))}
        records = {key: saved[key] for key, expected in zip(keys, hashes, strict=True)
                   if key in saved and saved[key]["split_sha256"] == expected}
        _publish(directory, records)

    for row, key, expected in zip(rows, keys, hashes, strict=True):
        previous = records.get(key)
        if previous is not None and (not retry_failed or not previous["diagnostics"]["failures"]):
            continue
        print(f"Extracting task {key[0]} ({row['dataset_name']})", flush=True)
        start = perf_counter()
        try:
            features, diagnostics = _extract_task(directory, cache, row, expected, max_memory_bytes)
        except Exception as exc:
            reason = f"Task preparation: {type(exc).__name__}: {exc}"
            features = dict.fromkeys(LANDMARK_COLUMNS, np.nan)
            diagnostics = dict(model_seconds=dict.fromkeys(LANDMARK_COLUMNS, 0.0),
                               failures=dict.fromkeys(LANDMARK_COLUMNS, reason))
        diagnostics["task_seconds"] = perf_counter() - start
        if previous is not None:
            retained = {}
            for name, score in previous["features"].items():
                if score is not None and not np.isfinite(features[name]):
                    features[name] = score
                    retained[name] = diagnostics["failures"].pop(name)
            if retained:
                diagnostics["retained_after_retry"] = retained
        records[key] = dict(task_id=key[0], split_id=key[1], split_sha256=expected,
                            features={name: float(value) if np.isfinite(value) else None
                                      for name, value in features.items()},
                            diagnostics=diagnostics)
        save_json(checkpoint, list(records.values()))
        _publish(directory, records)
    return len(records), sum(bool(row["diagnostics"]["failures"]) for row in records.values())


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=root / "data/cache/openml")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry completed tasks with any missing landmark scores")
    parser.add_argument("--max-memory-bytes", type=int, default=MAX_MEMORY_BYTES,
                        help="Estimated dense allocation limit per model and fold")
    args = parser.parse_args()
    if args.max_memory_bytes <= 0:
        parser.error("--max-memory-bytes must be positive")
    completed, failed = benchmark_features(root / "data", args.cache_dir,
                                           retry_failed=args.retry_failed,
                                           max_memory_bytes=args.max_memory_bytes)
    print(f"Saved {completed} splits, including {failed} with missing landmark scores")


if __name__ == "__main__":
    main()
