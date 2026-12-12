"""Evaluate candidate classifiers on saved holdouts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALGORITHMS = ("logistic_regression", "knn", "decision_tree", "random_forest", "xgboost")

from .runner import run

__all__ = ["run", "ALGORITHMS"]
