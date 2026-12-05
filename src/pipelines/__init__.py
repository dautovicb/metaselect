from .base import CandidatePipeline
from .algorithms.decision_tree import DecisionTreePipeline
from .algorithms.knn import KNNPipeline
from .algorithms.logistic_regression import LogisticRegressionPipeline
from .algorithms.random_forest import RandomForestPipeline
from .algorithms.xgboost import XGBoostPipeline

# these five candidates predict an answer for each original row, such as whether
# a customer will cancel. the later recommender has a different question:
# how well will each candidate do on a dataset with these characteristics?
# store classes here so each experiment starts with a fresh model.
CANDIDATES = {
    "logistic_regression": LogisticRegressionPipeline,
    "knn": KNNPipeline,
    "decision_tree": DecisionTreePipeline,
    "random_forest": RandomForestPipeline,
    "xgboost": XGBoostPipeline,
}


def build_pipeline(name, config=None, categorical_columns=()) -> CandidatePipeline:
    """Create a fresh candidate with optional estimator settings and declared categories."""
    if name not in CANDIDATES:
        raise ValueError(f"Unknown algorithm {name!r}. Choose from {', '.join(CANDIDATES)}")
    # one call builds one model. the runner can try all five on the same saved rows
    # and compare their predictions with the answers recorded for those rows.
    pipeline_class = CANDIDATES[name]
    return pipeline_class(config, categorical_columns=categorical_columns)
