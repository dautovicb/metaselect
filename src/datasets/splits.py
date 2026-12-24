"""Create partitions during collection and validate saved positions during benchmarking."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42
TEST_SIZE = 0.2


def split_dataset(X: pd.DataFrame, y: pd.Series):
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise TypeError("Expected a pandas DataFrame and Series")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have identical row indices")
    if len(X) < 2 or X.shape[1] == 0:
        raise ValueError("Need at least two samples and one input feature")
    if y.isna().any() or y.nunique() < 2:
        raise ValueError("Classification requires at least two classes and no missing labels")
    positions = np.arange(len(X))
    reason = ""
    try:
        train, test = train_test_split(
            positions, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
        )
        strategy = "stratified_shuffle"
    except ValueError as exc:
        reason = str(exc)
        train, test = train_test_split(
            positions, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=None
        )
        strategy = "unstratified_shuffle"
    if set(y.iloc[train]) != set(y):
        raise ValueError("Training partition must contain every target class")
    return train, test, strategy, reason


def split_bytes(task_id, dataset_id, train, test, strategy, reason):
    """Canonical bytes used by both collection and checksum-verified restoration."""
    return (json.dumps({
        "task_id": int(task_id), "split_id": "holdout_0", "dataset_id": int(dataset_id),
        "split_seed": SPLIT_SEED, "test_size": TEST_SIZE,
        "strategy": strategy, "fallback_reason": reason,
        "train_positions": train.tolist(), "test_positions": test.tolist(),
    }, indent=2) + "\n").encode()


def partitions(row, split):
    """Return the saved training and test positions in their original order."""
    expected = dict(task_id=int(row["task_id"]), dataset_id=int(row["dataset_id"]),
                    split_id=row["split_id"], split_seed=SPLIT_SEED, test_size=TEST_SIZE,
                    strategy=row["split_strategy"], fallback_reason=row["split_fallback_reason"])
    for key, value in expected.items():
        if split[key] != value:
            raise ValueError(f"Saved split mismatch for {key}")
    if split["strategy"] not in ("stratified_shuffle", "unstratified_shuffle"):
        raise ValueError("Unknown saved split strategy")
    train, test = split["train_positions"], split["test_positions"]
    n = int(row["total_n_samples"])
    if (not train or not test or len(train) != int(row["train_rows"])
            or len(test) != int(row["test_rows"]) or len(test) != (n + 4) // 5):
        raise ValueError("Invalid partition sizes")
    positions = train + test
    if (len(positions) != n or any(type(i) is not int for i in positions)
            or set(positions) != set(range(n))):
        raise ValueError("Positions must cover each source row exactly once")
    return train, test
