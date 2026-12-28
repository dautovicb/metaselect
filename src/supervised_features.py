"""Training-only feature/target associations for the benchmark."""
import csv
import json

import numpy as np
import pandas as pd

from .columns import split_columns

MI_COLUMNS = ["mean_mutual_information", "max_mutual_information",
              "std_mutual_information", "mean_normalized_mutual_information"]
FISHER_COLUMNS = ["mean_fisher_score", "max_fisher_score"]


def _entropy(codes):
    counts = np.bincount(codes)
    p = counts[counts > 0] / len(codes)
    return -np.sum(p * np.log2(p))


def _fisher(values, labels):
    """Bounded multiclass Fisher ratio B/(B+W), weighted by class size."""
    if values.min() == values.max():
        return 0.0
    scaled = values / np.max(np.abs(values))
    centered = scaled - scaled.mean()
    total = np.sum(centered ** 2)
    counts = np.bincount(labels)
    sums = np.bincount(labels, weights=centered)
    present = counts > 0
    between = np.sum(sums[present] ** 2 / counts[present])
    return float(np.clip(between / total, 0, 1))


def _numeric_codes(values):
    # Keep discrete values distinct. For continuous data, use training deciles.
    unique = np.unique(values)
    if len(unique) <= 10:
        return np.searchsorted(unique, values)
    cuts = np.unique(np.quantile(values, np.arange(1, 10) / 10))
    return np.searchsorted(cuts, values, side="left")


def extract_supervised_features(X_train, y_train, *, categorical_columns=None):
    """Estimate mutual information in bits and numeric class separation."""
    if not X_train.index.equals(y_train.index) or y_train.isna().any() or not len(y_train):
        raise ValueError("Expected aligned, nonempty training data without missing targets")
    labels, classes = pd.factorize(y_train)
    entropy = _entropy(labels)
    numeric, categorical = split_columns(X_train, categorical_columns)
    scores, information = [], []
    numeric_positions = set(numeric)
    for i in numeric + categorical:
        column = X_train.iloc[:, i]
        if i in numeric_positions:
            values = column.to_numpy(dtype=float, na_value=np.nan)
            valid = np.isfinite(values)
            if not valid.any():
                continue
            scores.append(_fisher(values[valid], labels[valid]))
            codes = np.zeros(len(labels), dtype=int)
            codes[valid] = _numeric_codes(values[valid]) + 1
        else:
            # Pool singletons so unique identifiers cannot memorize the target.
            codes = pd.factorize(column)[0] + 1
            codes[(codes > 0) & (np.bincount(codes)[codes] == 1)] = codes.max() + 1
        # Zero is the missing-value category. Factorize observed pairs only.
        joint = pd.factorize(codes * len(classes) + labels)[0]
        mi = _entropy(codes) + entropy - _entropy(joint)
        information.append(float(np.clip(mi, 0, entropy)))

    mean = np.mean(information) if information else np.nan
    values = [mean, max(information, default=np.nan),
              np.std(information) if information else np.nan,
              mean / entropy if entropy else np.nan,
              np.mean(scores) if scores else np.nan, max(scores, default=np.nan)]
    return dict(zip(MI_COLUMNS + FISHER_COLUMNS, values, strict=True))


def benchmark_features(directory, cache):
    from .benchmark.metadata import digest
    from .datasets import load_saved_task, partitions, split_dataset
    from .datasets.splits import split_bytes

    hashes = pd.read_csv(directory / "splits.csv").set_index("task_id").split_sha256
    with (directory / "dataset_summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            print(f"Extracting task {row['task_id']} ({row['dataset_name']})", flush=True)
            X, y = load_saved_task(row, cache)
            path = directory / row["split_file"]
            data = path.read_bytes() if path.exists() else split_bytes(
                row["task_id"], row["dataset_id"], *split_dataset(X, y)
            )
            if digest(data) != hashes[int(row["task_id"])]:
                raise ValueError(f"Split checksum mismatch for {path}")
            train, _ = partitions(row, json.loads(data))
            features = extract_supervised_features(
                X.iloc[train], y.iloc[train], categorical_columns=json.loads(row["categorical_columns"])
            )
            yield {"task_id": int(row["task_id"]), "split_id": row["split_id"], **features}
            del X, y
