"""Isolated task loading and candidate evaluation for src.benchmark."""
import json
import math
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter
import traceback
import warnings


def evaluate(job, directory, result, stage):
    import numpy as np
    from sklearn.metrics import f1_score
    from threadpoolctl import threadpool_limits
    from ..pipelines import build_pipeline

    random.seed(42)
    np.random.seed(42)
    stage("load")
    with (directory / "data.pkl").open("rb") as stream:
        X, y, train, test = pickle.load(stream)
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    if y_train.nunique() < 2 or not y_test.isin(y_train).all():
        raise ValueError("Training requires at least two classes and every test label")
    categories = json.loads(job["row"]["categorical_columns"])
    if not isinstance(categories, list) or not set(categories).issubset(X.columns):
        raise ValueError("Invalid categorical columns")

    stage("configure")
    model = build_pipeline(job["algorithm"], job["config"], categories)
    with threadpool_limits(limits=1):
        stage("fit")
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start
        stage("predict")
        start = perf_counter()
        predicted = model.predict(X_test)
        prediction_seconds = perf_counter() - start

    stage("score")
    labels = model.classes_
    if predicted.shape != (len(test),) or not np.isin(predicted, labels).all():
        raise ValueError("Expected one known class per test row")
    score = float(f1_score(y_test, predicted, labels=labels, average="macro", zero_division=0))
    if not math.isfinite(score):
        raise ValueError("Nonfinite macro-F1")
    counts = y_test.value_counts().reindex(labels, fill_value=0).to_numpy(dtype=int)
    result.update(macro_f1=score, fit_seconds=fit_seconds, prediction_seconds=prediction_seconds,
                  training_labels=labels.tolist(), test_counts=counts.tolist(),
                  absent_classes=labels[counts == 0].tolist(),
                  predictions=dict(test_positions=test, y_true=y_test.tolist(),
                                   y_pred=predicted.tolist()))


def resolve_configs(specs):
    from ..pipelines import build_pipeline

    for spec in specs.values():
        try:
            model = build_pipeline(spec["algorithm"], spec["overrides"])
            estimator = model.configured_estimator(spec["n_classes"])
            spec["parameters"] = model.estimator_settings(estimator)
        except (TypeError, ValueError) as exc:
            # Evaluation will record this as a failure for each affected pair.
            spec["configuration_error"] = str(exc)
    return specs


def main(directory):
    job = json.loads((directory / "job.json").read_text())
    result = {}

    def stage(name):
        result["stage"] = name
        (directory / "stage").write_text(name)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if "configurations" in job:
                stage("configure")
                result["configurations"] = resolve_configs(job["configurations"])
            elif "algorithm" in job:
                stage("setup")
                evaluate(job, directory, result, stage)
            else:
                from ..datasets import load_saved_task, partitions, split_dataset
                from ..datasets.splits import split_bytes
                from .metadata import digest
                from .memory import check_matrix

                row = job["row"]
                split = directory / "split"
                stage("download")
                X, y = load_saved_task(row, job["cache"])
                stage("split")
                if not split.exists():
                    data = split_bytes(row["task_id"], row["dataset_id"], *split_dataset(X, y))
                    if digest(data) != job["split_sha256"]:
                        raise ValueError("Reconstructed split checksum mismatch")
                    split.write_bytes(data)
                train, test = partitions(row, json.loads(split.read_bytes()))
                stage("memory_preflight")
                check_matrix(X, train, json.loads(job["row"]["categorical_columns"]))
                with (directory / "data.pkl").open("wb") as stream:
                    pickle.dump((X, y, train, test), stream, protocol=pickle.HIGHEST_PROTOCOL)
            result.update(status="ok", stage="")
            json.dumps(result, allow_nan=False)
        except Exception as exc:
            status = "error"
            if isinstance(exc, MemoryError) or any(message in str(exc).lower() for message in (
                "bad_alloc", "out of memory", "cannot allocate memory", "unable to allocate"
            )):
                status = "memory_limit"
            elif result["stage"] in ("load", "split", "download"):
                status = "invalid_input"
            result = dict(status=status, stage=result["stage"] or "serialize",
                          error_type=type(exc).__name__,
                          error=str(exc), traceback=traceback.format_exc())
    result["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    (directory / "out.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
