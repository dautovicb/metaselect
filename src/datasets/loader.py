"""Shared OpenML access for collection and benchmarking. No split generation."""
import os
from pathlib import Path

import openml


def configure_cache(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(directory.resolve()))


def classification_task(task_id: int):
    task = openml.tasks.get_task(task_id, download_splits=False)
    if task.task_type_id != openml.tasks.TaskType.SUPERVISED_CLASSIFICATION:
        raise ValueError(f"Unsupported task type {task.task_type_id}; need classification")
    return task


def load_dataset(task):
    """Read the original predictors and target in OpenML row order."""
    # OpenML serves truncated Parquet files for Helena, Riccardo and Albert.
    # Select the original ARFF for these IDs during both collection and scoring.
    use_arff = task.dataset_id in {41169, 41161, 41147}
    previous = os.environ.get("OPENML_SKIP_PARQUET")
    try:
        if use_arff:
            os.environ["OPENML_SKIP_PARQUET"] = "true"
        dataset = task.get_dataset()
        X, y, indicators, names = dataset.get_data(
            target=task.target_name, dataset_format="dataframe"
        )
    finally:
        if use_arff:
            if previous is None:
                os.environ.pop("OPENML_SKIP_PARQUET", None)
            else:
                os.environ["OPENML_SKIP_PARQUET"] = previous
    categorical = [name for name, flag in zip(names, indicators, strict=True) if flag]
    return dataset, X, y, categorical


def load_saved_task(row, cache):
    """Check the original data against the summary before benchmarking."""
    configure_cache(Path(cache))
    task = classification_task(int(row["task_id"]))
    dataset, X, y, _ = load_dataset(task)
    for field, value in {
        "task_id": task.task_id, "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version, "target_name": task.target_name,
    }.items():
        if str(value) != row[field]:
            raise ValueError(f"{field} mismatch: expected {row[field]}, got {value}")
    checksum = getattr(dataset, "md5_checksum", None)
    if checksum and row.get("dataset_md5") and checksum != row["dataset_md5"]:
        raise ValueError("Dataset checksum mismatch")
    if X.shape != (int(row["total_n_samples"]), int(row["total_n_features"])):
        raise ValueError("Dataset dimensions mismatch")
    if not X.index.equals(y.index) or y.isna().any():
        raise ValueError("Misaligned or missing targets")
    if y.nunique() != int(row["total_n_classes"]):
        raise ValueError("Class count mismatch")
    return X, y
