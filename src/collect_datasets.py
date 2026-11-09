import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

from .meta_features import (
    CORRELATION_MAX_FEATURES, CORRELATION_SEED, FEATURE_COLUMNS,
    extract_meta_features,
)

LOGGER = logging.getLogger(__name__)
SUITE_ID = 99
SPLIT_SEED = 42
TEST_SIZE = 0.2
PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_COLUMNS = [
    "task_id", "split_id", "dataset_id", "dataset_name", "dataset_version",
    "target_name", "dataset_md5", "total_n_samples", "total_n_features",
    "total_n_classes", "train_rows", "test_rows", "split_strategy",
    "split_fallback_reason", "split_file", "categorical_columns",
]
FAILURE_COLUMNS = ["suite_id", "task_id", "dataset_id", "dataset_name", "stage",
                   "error_type", "reason"]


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


def library_versions() -> dict:
    return {
        "python_version": platform.python_version(),
        **{f"{name.replace('-', '_')}_version": version(name)
           for name in ("openml", "pandas", "numpy", "scikit-learn")},
    }


def collect_datasets(limit: int = 10, output_dir: Path | None = None,
                     cache_dir: Path | None = None) -> dict:
    """Process tasks in ascending ID order until limit successes or exhaustion.

    Rewrites this run's CSVs; existing OpenML cache entries are reused. Each task
    fails independently. Suite-level failures also produce audit outputs.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    output_dir = Path(output_dir or PROJECT_ROOT / "data/processed")
    cache_dir = Path(cache_dir or PROJECT_ROOT / "data/cache/openml")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(cache_dir.resolve()))
    versions = library_versions()
    rows, failures, attempted = [], [], []
    task_ids = []
    started = datetime.now(timezone.utc).isoformat()
    try:
        suite = openml.study.get_suite(SUITE_ID)
        task_ids = sorted(set(int(task_id) for task_id in suite.tasks))
    except Exception as exc:
        failures.append(dict(suite_id=SUITE_ID, stage="suite", error_type=type(exc).__name__,
                             reason=str(exc)))
        LOGGER.error("Unable to retrieve suite %s: %s", SUITE_ID, exc)

    for task_id in task_ids:
        if len(rows) >= limit:
            break
        attempted.append(task_id)
        context = dict(suite_id=SUITE_ID, task_id=task_id)
        stage = "task"
        try:
            task = openml.tasks.get_task(task_id, download_splits=False)
            if task.task_type_id != openml.tasks.TaskType.SUPERVISED_CLASSIFICATION:
                raise ValueError(f"Unsupported task type {task.task_type_id}; need classification")
            context["dataset_id"] = int(task.dataset_id)
            stage = "download"
            dataset = task.get_dataset()
            context["dataset_name"] = dataset.name
            X, y, categorical_indicator, attribute_names = dataset.get_data(
                target=task.target_name, dataset_format="dataframe"
            )
            stage = "split"
            train, test, strategy, reason = split_dataset(X, y)
            stage = "extraction"
            categorical_columns = [name for name, categorical in
                                   zip(attribute_names, categorical_indicator, strict=True)
                                   if categorical]
            features = extract_meta_features(
                X.iloc[train], y.iloc[train], categorical_columns=categorical_columns
            )
            split_id = "holdout_0"
            split_file = f"splits/task_{task_id}.json"
            metadata = {
                **context, "split_id": split_id, "dataset_version": dataset.version,
                "target_name": task.target_name,
                "dataset_md5": getattr(dataset, "md5_checksum", None),
                "total_n_samples": len(X), "total_n_features": X.shape[1],
                "total_n_classes": y.nunique(), "train_rows": len(train),
                "test_rows": len(test), "split_seed": SPLIT_SEED,
                "test_size": TEST_SIZE, "split_strategy": strategy,
                "split_fallback_reason": reason, "split_file": split_file,
                "categorical_columns": json.dumps(categorical_columns),
            }
            stage = "save_split"
            split_path = output_dir / split_file
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(json.dumps({
                "task_id": task_id, "split_id": split_id, "dataset_id": int(task.dataset_id),
                "split_seed": SPLIT_SEED, "test_size": TEST_SIZE,
                "strategy": strategy, "fallback_reason": reason,
                "train_positions": train.tolist(), "test_positions": test.tolist(),
            }, indent=2) + "\n", encoding="utf-8")
            rows.append({**metadata, **features})
            LOGGER.info("%s | task=%s | samples=%s | features=%s | classes=%s | %s",
                        dataset.name, task_id, len(X), X.shape[1], y.nunique(), strategy)
        except Exception as exc:
            failures.append({**context, "stage": stage,
                             "error_type": type(exc).__name__, "reason": str(exc)})
            LOGGER.warning("Skipping task %s at %s: %s: %s",
                           task_id, stage, type(exc).__name__, exc)

    pd.DataFrame(rows, columns=["task_id", "split_id"] + FEATURE_COLUMNS).to_csv(
        output_dir / "meta_features.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(rows, columns=METADATA_COLUMNS).to_csv(
        output_dir / "dataset_summary.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(
        output_dir / "failed_datasets.csv", index=False
    )
    manifest = {
        "suite_id": SUITE_ID, "requested_limit": limit,
        "successful_datasets": len(rows), "failed_attempts": len(failures),
        "suite_task_ids": task_ids, "attempted_task_ids": attempted,
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_directory": str(cache_dir.resolve()), "split_seed": SPLIT_SEED,
        "test_size": TEST_SIZE, "correlation_seed": CORRELATION_SEED,
        "correlation_max_features": CORRELATION_MAX_FEATURES,
        "extraction_schema_version": 2, **versions,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Processed %s/%s requested datasets; %s failures. Outputs: %s",
                len(rows), limit, len(failures), output_dir)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10,
                        help="Number of successful datasets requested (default: 10)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data/cache/openml")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = collect_datasets(args.limit, args.output_dir, args.cache_dir)
    return 0 if manifest["successful_datasets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
