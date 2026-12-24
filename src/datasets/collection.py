"""Collect classification tasks, training meta-features and saved splits."""
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

import openml
import pandas as pd

from .splits import SPLIT_SEED, TEST_SIZE, split_dataset
from .loader import classification_task, configure_cache, load_dataset
from ..meta_features import (
    CORRELATION_MAX_FEATURES, CORRELATION_SEED, FEATURE_COLUMNS,
    extract_meta_features,
)

LOGGER = logging.getLogger(__name__)
SUITE_ID = 99
PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_COLUMNS = [
    "task_id", "split_id", "dataset_id", "dataset_name", "dataset_version",
    "target_name", "dataset_md5", "total_n_samples", "total_n_features",
    "total_n_classes", "train_rows", "test_rows", "split_strategy",
    "split_fallback_reason", "split_file", "categorical_columns",
]
FAILURE_COLUMNS = ["suite_id", "task_id", "dataset_id", "dataset_name", "stage",
                   "error_type", "reason"]


def library_versions() -> dict:
    return {
        "python_version": platform.python_version(),
        **{f"{name.replace('-', '_')}_version": version(name)
           for name in ("openml", "pandas", "numpy", "scikit-learn")},
    }


def collect_datasets(limit: int = 10, output_dir: Path | None = None,
                     cache_dir: Path | None = None, *,
                     tasks: list[int] | None = None) -> dict:
    """Process tasks in ascending ID order until limit successes or exhaustion.

    Rewrites this run's CSVs; existing OpenML cache entries are reused. Each task
    fails independently. Suite-level failures also produce audit outputs.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    output_dir = Path(output_dir or PROJECT_ROOT / "data/processed")
    cache_dir = Path(cache_dir or PROJECT_ROOT / "data/cache/openml")
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_cache(cache_dir)
    versions = library_versions()
    rows, failures, attempted = [], [], []
    suite_id = SUITE_ID if tasks is None else None
    task_ids = []
    started = datetime.now(timezone.utc).isoformat()
    try:
        if tasks is None:
            tasks = openml.study.get_suite(SUITE_ID).tasks
        task_ids = sorted(set(int(task_id) for task_id in tasks))
    except Exception as exc:
        failures.append(dict(suite_id=suite_id, stage="suite", error_type=type(exc).__name__,
                             reason=str(exc)))
        LOGGER.error("Unable to retrieve suite %s: %s", SUITE_ID, exc)

    for task_id in task_ids:
        if len(rows) >= limit:
            break
        attempted.append(task_id)
        context = dict(suite_id=suite_id, task_id=task_id)
        stage = "task"
        try:
            task = classification_task(task_id)
            context["dataset_id"] = int(task.dataset_id)
            stage = "download"
            dataset, X, y, categorical_columns = load_dataset(task)
            context["dataset_name"] = dataset.name
            stage = "split"
            train, test, strategy, reason = split_dataset(X, y)
            stage = "extraction"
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
        "suite_id": suite_id, "requested_limit": limit,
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
