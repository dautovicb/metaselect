"""Evaluation metrics for algorithm recommendations."""

import numpy as np
import pandas as pd

from ..benchmark import ALGORITHMS


def candidate_order(values):
    """Rank descending, preserving benchmark order for ties."""
    # Validate predicted values.
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")

    return np.argsort(-values, kind="stable")


def split_metrics(observed, predicted, *, predict_scores=True):
    """Evaluate recommendations for one dataset split."""

    actual = np.asarray(observed, dtype=float)
    values = np.asarray(predicted, dtype=float)

    # Validate the number of candidates.
    if actual.shape != (len(ALGORITHMS),) or values.shape != actual.shape:
        raise ValueError("Expected five observed and five predicted values")

    order = candidate_order(values)

    # Validate observed macro-F1 scores.
    if not ((actual >= 0) & (actual <= 1)).all():
        raise ValueError("Invalid macro-F1 score")

    ranked = actual[order]
    best = actual.max()

    # Calculate NDCG across all five candidates.
    positions = np.arange(1, len(ALGORITHMS) + 1)
    discounts = 1 / np.log2(positions + 1)

    dcg = np.sum(ranked * discounts)
    ideal_dcg = np.sum(np.sort(actual)[::-1] * discounts)

    # Calculate recommendation and ranking metrics.
    result = {
        "recommendation": ALGORITHMS[order[0]],
        "best_macro_f1": float(best),
        "selected_macro_f1": float(ranked[0]),
        "regret": float(best - ranked[0]),
        "top1": int(ranked[0] == best),
        "top3": int(best in ranked[:3]),
        "ndcg": float(dcg / ideal_dcg) if ideal_dcg > 0 else 1.0,
    }

    # Calculate prediction errors for score-based methods.
    if predict_scores:
        errors = values - actual

        result["mae"] = float(np.mean(np.abs(errors)))
        result["rmse"] = float(np.sqrt(np.mean(errors ** 2)))

    return result

def print_metrics(result):
    """Display evaluation metrics for a single split."""

    print("\nEvaluation results:")
    print(pd.Series(result).to_string(float_format="{:.4f}".format))

def summarize(per_split):
    """Average split metrics by task and by dataset group."""

    if per_split.empty:
        raise ValueError("No evaluated splits")

    data = per_split.copy()

    metrics = ["regret", "top1", "top3", "ndcg"]

    # Average squared errors before taking the square root.
    if "rmse" in data:
        metrics.extend(["mae", "rmse"])
        data["rmse"] = data["rmse"] ** 2

    # Average splits within each task.
    tasks = data.groupby(
        ["dataset_group_id", "task_id"]
    )[metrics].mean()

    # Average tasks within each dataset group.
    groups = tasks.groupby("dataset_group_id").mean()

    # Calculate both group-level and task-level averages.
    summary = pd.DataFrame({
        "group_macro": groups.mean(),
        "task_macro": tasks.mean(),
    }).T

    # Calculate the final RMSE.
    if "rmse" in summary:
        summary["rmse"] = np.sqrt(summary["rmse"])

    return summary.rename_axis("weighting")
