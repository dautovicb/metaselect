from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

from .preprocessing import preprocessing


# every algorithm needs the same label mapping and train/test rules. each small
# algorithm file supplies its own estimator, so those shared rules live here once.
class CandidatePipeline(ClassifierMixin, BaseEstimator, ABC):
    scale = False

    def __init__(self, config=None, categorical_columns=()):
        self.config = config
        self.categorical_columns = categorical_columns

    @abstractmethod
    def make_estimator(self, n_classes):
        """Build the candidate with its benchmark defaults."""

    def configured_estimator(self, n_classes):
        model = self.make_estimator(n_classes)
        if self.config:
            # for {"max_depth": 3}, the double star passes max_depth=3 to the model.
            # this lets the runner use the same interface for different algorithms.
            model.set_params(**self.config)

        return model

    def fit(self, X, y):
        # each input row needs its own answer. a different row order can pair one customer
        # with another customer's answer, even when both tables have the same length.
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("X and y must have identical row indices")
        # a missing age can be filled in. a missing answer gives us nothing to learn from.
        if pd.isna(y).any():
            raise ValueError("Missing target labels are unsupported")

        # learn the answer codes from training labels so test labels cannot affect the mapping.
        encoder = LabelEncoder()
        # for example, fit learns "no" = 0 and "yes" = 1. transform uses those codes
        # to turn ["yes", "no", "yes"] into [1, 0, 1] for the model.
        labels = encoder.fit_transform(y)
        n_classes = len(encoder.classes_)
        if n_classes < 2:
            raise ValueError("Training requires at least two classes")

        model = self.configured_estimator(n_classes)
        prepare_inputs = preprocessing(X, self.categorical_columns, self.scale)
        pipeline = Pipeline([
            ("preprocess", prepare_inputs),
            ("model", model),
        ])
        # fitting both steps on the same rows keeps test values out of medians and category lists.
        pipeline.fit(X, labels)
        self.encoder_ = encoder
        # the runner gives each training class equal weight in macro-f1. if all
        # answers for two classes are correct but a third is absent from both the
        # test answers and predictions, the three scores average to two thirds.
        self.classes_ = encoder.classes_
        self.pipeline_ = pipeline
        return self

    def predict(self, X):
        check_is_fitted(self, "pipeline_")
        # only the inputs come in here. the runner keeps the real answers for scoring later.
        predicted_codes = self.pipeline_.predict(X)
        # inverse_transform reads the saved dictionary backwards. with "no" = 0
        # and "yes" = 1, a prediction of 1 becomes "yes" for comparison with the real answer.
        return self.encoder_.inverse_transform(predicted_codes)

    def resolved_config(self):
        """Return estimator settings with the NaN sentinel spelled out for JSON."""
        check_is_fitted(self, "pipeline_")
        # record defaults too, so someone reading a score knows which settings produced it.
        return self.estimator_settings(self.pipeline_["model"])

    @staticmethod
    def estimator_settings(model):
        params = model.get_params(deep=False)
        for name, value in params.items():
            if isinstance(value, float) and np.isnan(value):
                params[name] = "NaN"
        return params
