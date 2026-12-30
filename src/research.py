"""Benchmark views for the dashboard's research pages."""
import pandas as pd

from .automl import QUALITY_COLUMNS
from .benchmark import ALGORITHMS, ROOT
from .meta_dataset import SPLIT
from .meta_evaluation.folds import PAIR
from .meta_evaluation.regression import evaluate_regression

RESULTS = ROOT / "results"
CURRENT = "XGBRegressor + MI"
METHODS = {
    "most_frequent": "Most frequent winner", "single_best": "Single best",
    "random_forest": "Random forest classifier", "xgb_ranker": "XGBRanker",
    "xgb_regressor": "XGBRegressor", "weighted_pairwise_rf": "Weighted pairwise RF",
}
FEATURES = {"baseline": "", "information": " + MI", "fisher": " + Fisher",
            "both": " + MI + Fisher", "information_landmarks": " + MI + landmarks",
            "size": " (size only)"}


def method_name(method, variant="baseline"):
    if method == "regressor_information":
        return CURRENT
    if method.startswith(("weighted_", "unweighted_")) and method != "weighted_pairwise_rf":
        weighting, variant = method.split("_")
        return weighting.capitalize() + " pairwise RF" + FEATURES[variant]
    return METHODS[method] + FEATURES[variant]


def experiments(filename):
    """Keep one copy of configurations repeated as controls across experiments."""
    frames = []
    for experiment in ("baseline", "supervised", "pairwise", "landmarking"):
        if experiment == "supervised" and filename == "per_split":
            continue  # This experiment publishes aggregate metrics only.
        rows = pd.read_csv(RESULTS / experiment / f"{filename}.csv")
        if experiment == "baseline" and filename == "summary":
            rows = rows.loc[rows.weighting.eq("group_macro")].copy()
        rows["method"] = [method_name(row.method, getattr(row, "variant", "baseline"))
                          for row in rows.itertuples()]
        frames.append(rows)
    keys = ["method"] + (SPLIT if filename == "per_split" else [])
    return pd.concat(frames, ignore_index=True).drop_duplicates(keys)


def benchmark_predictions(table):
    """Reproduce Upload's score model with each test family excluded from training."""
    plan = pd.read_csv(RESULTS / "baseline/folds.csv")
    scores, _ = evaluate_regression(plan, table.drop(columns="batch_id"), feature_columns=QUALITY_COLUMNS)
    scores["predicted_macro_f1"] = scores.predicted_macro_f1.clip(0, 1)
    times = pd.read_csv(RESULTS / "training_time/predictions.csv")
    return (table.merge(scores[PAIR + ["fold", "rank", "predicted_macro_f1"]], on=PAIR, validate="one_to_one")
            .merge(times[PAIR + ["fold", "predicted_seconds"]], on=PAIR + ["fold"],
                   how="left", validate="one_to_one"))


def algorithm_summary(complete):
    """Count all tied winners and one quality recommendation per complete task."""
    winners = complete.macro_f1.eq(complete.groupby(SPLIT).macro_f1.transform("max"))
    return (complete.assign(win=winners, picked=complete["rank"].eq(1))
            .groupby("algorithm").agg(macro_f1=("macro_f1", "mean"), fit_seconds=("fit_seconds", "median"),
                                      wins=("win", "sum"), picks=("picked", "sum"))
            .reindex(ALGORITHMS).reset_index().sort_values("macro_f1", ascending=False))
