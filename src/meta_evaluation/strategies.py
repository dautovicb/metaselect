"""Recommendation strategies for grouped meta-evaluation."""

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier

from ..benchmark import ALGORITHMS


class WinnerClassifier:
    """Adapt winner probabilities to the evaluator's fixed candidate order."""

    def __init__(self, classifier):
        self.classifier = classifier

    def fit(self, features, scores):
        # argmax chooses the first tied winner in benchmark order.
        self.classifier.fit(features, np.argmax(scores, axis=1))
        return self

    def predict(self, features):
        # Candidates that never won in training have no probability column.
        probabilities = np.zeros((len(features), len(ALGORITHMS)))
        probabilities[:, self.classifier.classes_] = self.classifier.predict_proba(features)
        return probabilities


# The mean regressor ranks by training macro-F1 (Single Best Algorithm).
# The prior ranks by frequency and has the same top pick as most_frequent.
STRATEGIES = {
    "single_best": DummyRegressor(strategy="mean"),
    "most_frequent": DummyClassifier(strategy="prior"),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
}


def make_recommender(estimator):
    """Return a fresh score predictor or winner ranker for one fold."""
    model = clone(estimator)
    return WinnerClassifier(model) if is_classifier(model) else model
