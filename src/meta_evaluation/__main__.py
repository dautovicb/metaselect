"""Compare recommendation strategies on grouped evaluation folds."""
import argparse
import json
from functools import partial
from io import StringIO
from pathlib import Path
import pandas as pd
import sklearn
import xgboost
from sklearn.base import is_classifier

from ..benchmark import ALGORITHMS, ROOT
from ..expanded_dataset import CC18, EXPANDED, build_expanded_dataset
from ..meta_features import FEATURE_COLUMNS
from ..meta_dataset import DATA_DIR, SPLIT, PILOT_TASKS
from .folds import assign_folds, check_results
from . import evaluate
from .metrics import summarize
from .ranking import RANKER_PARAMETERS, evaluate_ranking
from .regression import PARAMETERS, evaluate_regression, score_errors
from .strategies import STRATEGIES, make_recommender


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expanded", action="store_true",
                      help="Evaluate the verified CC18 and TabZilla collection")
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Use the ten pilot tasks"
    )

    parser.add_argument(
        "--table",
        type=Path,
        help="Alternative CC18 table for full or pilot evaluation"
    )

    args = parser.parse_args()

    if args.expanded and args.table:
        parser.error("--expanded uses the verified TabZilla table and inventory")

    directory = EXPANDED if args.expanded else DATA_DIR
    inventory = pd.read_csv(directory / "benchmark_inventory.csv")
    path = args.table or directory / "meta_dataset.csv"
    scope = "expanded" if args.expanded else "full"
    if args.expanded:
        # Only the audited two-batch merge can enter this scope. Keep the
        # single-batch guard in candidate_rows for all other input tables.
        rebuilt = build_expanded_dataset(CC18.parent / "tabzilla")
        snapshot = path.read_text()
        if rebuilt.to_csv(index=False) != snapshot:
            parser.error("Expanded meta-dataset differs from the verified benchmark batches")

        table = pd.read_csv(StringIO(snapshot))
        batches = sorted(table.pop("batch_id").unique())
    else:
        table = pd.read_csv(path)

    if args.pilot:
        scope = "pilot"

        inventory = inventory[
            inventory["task_id"].isin(PILOT_TASKS)
        ]

        table = table[
            table["task_id"].isin(PILOT_TASKS)
        ]

        if set(inventory["task_id"]) != set(PILOT_TASKS):
            parser.error("Pilot tasks missing from inventory")

    # Create the output directory.
    output_dir = ROOT / "reports/meta-evaluation" / scope
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse the saved assignments only if they match the current inventory.
    folds_path = output_dir / "folds.csv"
    plan = assign_folds(inventory)
    if folds_path.exists():
        saved = pd.read_csv(folds_path)
        if not saved.equals(plan):
            parser.error(f"Saved folds do not match inventory: {folds_path}")
        plan = saved

    # Validate candidate results.
    valid_rows, issues = check_results(plan, table)

    # Invalidate previous metrics before publishing new coverage, even if
    # this run skips evaluation or fails during model fitting.
    for name in (
        "per_split.csv", "summary.csv", "settings.json",
        "predictions.csv", "score_errors.csv", "rankings.csv",
    ):
        (output_dir / name).unlink(missing_ok=True)

    if not folds_path.exists():
        plan.to_csv(folds_path, index=False)
    issues.to_csv(output_dir / "exclusions.csv", index=False)

    # Count tasks and groups in each fold.
    coverage = plan.groupby("fold").agg(
        splits=("task_id", "size"),
        groups=("dataset_group_id", "nunique")
    )

    # Count complete splits only once.
    complete = valid_rows.drop_duplicates(SPLIT)

    coverage["complete"] = (
        complete.groupby("fold").size()
        .reindex(coverage.index, fill_value=0)
    )

    # Calculate the number of excluded splits.
    coverage["excluded"] = (
        coverage["splits"] - coverage["complete"]
    )

    # Save the coverage report.
    coverage.to_csv(output_dir / "coverage.csv")

    # Display the evaluation summary.
    print("Evaluation scope:", scope)
    print("Total tasks:", len(plan))
    print("Total groups:", plan["dataset_group_id"].nunique())

    print("\nEvaluation coverage:")
    print(coverage)

    print("\nComplete splits:", len(complete))
    print("Excluded splits:", len(plan) - len(complete))

    # Check whether any group appears in multiple folds.
    group_counts = plan.groupby("dataset_group_id")["fold"].nunique()

    print("\nGroups in multiple folds:", (group_counts > 1).sum())

    # Display failure reasons by algorithm.
    if not issues.empty:
        print("\nExclusions by algorithm and reason:")
        print(pd.crosstab(issues["algorithm"], issues["reason"]))

    print("\nReports saved to:", output_dir)

    # Skip evaluation if a test fold has no complete splits.
    empty = coverage.index[
        coverage["complete"] == 0
    ].tolist()

    if empty:
        print("Evaluation skipped. Empty test folds:", empty)
        return

    results = {}
    summaries = {}
    for name, estimator in STRATEGIES.items():
        results[name], _ = evaluate(
            plan, table, partial(make_recommender, estimator),
            predict_scores=not is_classifier(estimator),
        )
        summaries[name] = summarize(results[name])

    predictions, results["xgb_regressor"] = evaluate_regression(plan, table)
    summaries["xgb_regressor"] = summarize(results["xgb_regressor"])
    rankings, results["xgb_ranker"] = evaluate_ranking(plan, table)
    summaries["xgb_ranker"] = summarize(results["xgb_ranker"])
    errors = score_errors(predictions)
    print("\nXGBRegressor measured scores:", errors["measured"])
    print("Excluded candidates:", errors["excluded"])
    print(f"MAE: {errors['mae']:.4f}, RMSE: {errors['rmse']:.4f}")
    rankings.to_csv(output_dir / "rankings.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame([errors]).to_csv(output_dir / "score_errors.csv", index=False)

    per_split = pd.concat(results, names=["method"]).reset_index(level="method")
    summary = pd.concat(summaries, names=["method", "weighting"])
    summary["tasks"] = complete["task_id"].nunique()
    summary["groups"] = complete["dataset_group_id"].nunique()
    per_split.to_csv(output_dir / "per_split.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")

    settings = {
        "xgboost_version": xgboost.__version__,
        "sklearn_version": sklearn.__version__,
        "algorithm_order": ALGORITHMS,
        "features": FEATURE_COLUMNS,
        "methods": {
            name: {"estimator": type(model).__name__, "parameters": model.get_params()}
            for name, model in STRATEGIES.items()
        },
    }
    settings["methods"]["xgb_regressor"] = {
        "estimator": "XGBRegressor",
        "parameters": PARAMETERS,
        "algorithm_encoding": "one-hot in algorithm_order",
    }
    settings["methods"]["xgb_ranker"] = {
        "estimator": "XGBRanker",
        "parameters": RANKER_PARAMETERS,
        "algorithm_encoding": "one-hot in algorithm_order",
        "query": SPLIT,
        "training": "complete splits only",
        "relevance": "macro_f1",
    }
    if args.expanded:
        settings["benchmark_batches"] = batches
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    print("\nEvaluation results:")
    print(summary.to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
