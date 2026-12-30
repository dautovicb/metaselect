"""Learn pairwise algorithm preferences within each complete dataset split."""

from functools import partial

from xgboost import XGBRanker

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT
from ..meta_features import FEATURE_COLUMNS
from . import validate_plan
from .candidates import TREE_PARAMETERS, evaluate_candidates
from .folds import KEYS, candidate_rows, check_results


RANKER_PARAMETERS = {**TREE_PARAMETERS, "objective": "rank:pairwise"}


def evaluate_ranking(plan, table, *, n_folds=5, feature_columns=FEATURE_COLUMNS, on_fold=None,
                     include_incomplete=False):
    """Return held-out relative scores and metrics for complete queries."""
    validate_plan(plan, n_folds)
    if include_incomplete:
        # Predict for incomplete tasks but exclude the entire query from fitting and metrics.
        rows, _ = candidate_rows(plan, table)
        incomplete = rows.groupby(SPLIT).macro_f1.transform("count").lt(len(ALGORITHMS))
        rows.loc[incomplete, "macro_f1"] = float("nan")
    else:
        rows, _ = check_results(plan, table)
    missing = sorted(set(plan["fold"]) - set(rows["fold"]))
    if missing:
        raise ValueError(f"No complete test splits in folds {missing}")

    if rows[SPLIT + feature_columns].drop_duplicates().duplicated(SPLIT).any():
        raise ValueError("Inconsistent meta-features for the same split")

    predictions = rows[KEYS + ["fold", "algorithm", "macro_f1"] + feature_columns].copy()
    return evaluate_candidates(
        predictions, partial(XGBRanker, **RANKER_PARAMETERS), n_folds=n_folds,
        feature_columns=feature_columns, on_fold=on_fold, ranking=True
    )
