import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.pipelines import CANDIDATES, build_pipeline


@pytest.fixture
def mixed():
    train = pd.DataFrame({
        "job": pd.array([1, 2] * 3, dtype="Int64"),
        "age": [1, np.nan, 3, 5, np.inf, -np.inf],
        "flag": [True, False] * 3,
        "empty": [np.nan] * 6,
        "word": pd.Categorical(["M", None] * 3, categories=["M", "held-out"]),
    })
    # the extreme age and new job occur only in test rows to expose accidental fitting on them.
    test = pd.DataFrame({
        "job": pd.array([99, 1], dtype="Int64"),
        "age": [1e12, np.nan],
        "flag": pd.array([None, True], dtype="boolean"),
        "empty": [np.nan, 7.0],
        "word": ["held-out", None],
    })
    return train, test


# five models, three kinds of input table, and two kinds of target make 30 cases.
# the same public calls must work whether a table contains numbers, categories, or both.
@pytest.mark.parametrize("algorithm", CANDIDATES)
@pytest.mark.parametrize("columns", [["age", "empty"], ["job", "flag", "word"], None])
@pytest.mark.parametrize("classes", [["no", "yes"], ["low", "medium", "high"]])
def test_fit_and_predict(mixed, algorithm, columns, classes):
    train, test = mixed
    if columns:
        train, test = train[columns], test[columns]
    declared = ["job"] if "job" in train else []
    labels = pd.Series(np.resize(classes, len(train)))
    candidate = build_pipeline(algorithm, categorical_columns=declared).fit(train, labels)

    predictions = candidate.predict(test)
    assert predictions.shape == (len(test),)
    assert set(predictions) <= set(classes)
    assert set(candidate.classes_) == set(classes)
    settings = candidate.resolved_config()
    # the runner needs to save these settings in a standard json file.
    json.dumps(settings, allow_nan=False)
    if algorithm == "xgboost":
        if len(classes) == 2:
            assert settings["objective"] == "binary:logistic"
            assert settings["eval_metric"] == "logloss"
            assert "num_class" not in settings
        else:
            assert settings["objective"] == "multi:softprob"
            assert settings["eval_metric"] == "mlogloss"
            assert settings["num_class"] == len(classes)


@pytest.mark.parametrize("algorithm", CANDIDATES)
def test_transform_uses_only_training_statistics_and_categories(mixed, algorithm):
    train, test = mixed
    candidate = build_pipeline(algorithm, categorical_columns=["job"])
    candidate.fit(train, ["no", "yes"] * 3)
    candidate.predict(test)
    transform = candidate.pipeline_["preprocess"]
    matrix = transform.transform(test)
    assert isinstance(matrix, np.ndarray) and matrix.dtype == np.float64
    # before scaling, the missing test age should become 3 and a missing value
    # should become 0 in the all-empty column. these are the two fill values we
    # can work out by hand. the huge test age must have no say in either one.
    age = [1e12, 3.0]
    if algorithm in ("knn", "logistic_regression"):
        # after imputation the six ages are 1, 3, 3, 5, 3, 3.
        age = (np.array(age) - 3) / np.sqrt(8 / 6)
    np.testing.assert_allclose(matrix[:, 0], age)
    # this column was empty in training. the two test rows check that a blank
    # gets the fallback zero and that an actual value of seven survives.
    np.testing.assert_array_equal(matrix[:, 1], [0, 7])
    # first test row: job 99 is new, the flag is missing for the first time,
    # and the word is new. that gives three pairs of zeros. its age still counts.
    # second test row: known job 1, a true flag, and a missing word seen in training.
    np.testing.assert_array_equal(matrix[:, 2:], [[0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 1, 0]])
    # the table lists "held-out" as a possible word, but no training row uses it.
    # giving it a column would mean learning categories from outside the training rows.
    encoder = transform.named_transformers_["categorical"][-1]
    assert [list(group) for group in encoder.categories_] == [
        ["V1", "V2"], ["VFalse", "VTrue"], ["M", "VM"],
    ]


def test_configuration_is_local_to_each_candidate(mixed):
    train, _ = mixed
    labels = ["no", "yes"] * 3
    custom = build_pipeline("decision_tree", {"max_depth": 2})
    default = build_pipeline("decision_tree")
    # the next benchmark should still get the standard tree depth even after an
    # experiment with a custom depth. otherwise results depend on run order.
    assert clone(custom).fit(train, labels).resolved_config()["max_depth"] == 2
    assert default.fit(train, labels).resolved_config()["max_depth"] is None


def test_refit_learns_only_current_classes(mixed):
    train, _ = mixed
    candidate = build_pipeline("xgboost")
    candidate.fit(train, ["a", "b", "c"] * 2)
    # switching datasets must replace both the old answer codes and the
    # three-class objective, or predictions could belong to the previous task.
    candidate.fit(train, [10, 20] * 3)
    assert list(candidate.classes_) == [10, 20]
    assert candidate.resolved_config()["objective"] == "binary:logistic"
    assert set(candidate.predict(train)) <= {10, 20}


@pytest.mark.parametrize("labels", [["only"] * 6, [None, "yes"] * 3])
def test_rejects_invalid_training_labels(mixed, labels):
    train, _ = mixed
    with pytest.raises(ValueError, match="classes|labels"):
        build_pipeline("knn").fit(train, labels)


def test_rejects_unknown_column_and_algorithm(mixed):
    train, _ = mixed
    with pytest.raises(ValueError, match="categorical columns"):
        build_pipeline("knn", categorical_columns=["absent"]).fit(train, [0, 1] * 3)
    with pytest.raises(ValueError, match="Unknown algorithm"):
        build_pipeline("unknown")


def test_integer_job_codes_still_match_when_test_rows_have_a_missing_job():
    train = pd.DataFrame({"job": [1, 2]})
    test = pd.DataFrame({"job": [1, 2, None]})
    model = build_pipeline("decision_tree", categorical_columns=["job"]).fit(train, ["a", "b"])

    encoded = model.pipeline_["preprocess"].transform(test)
    np.testing.assert_array_equal(encoded, [[1, 0], [0, 1], [0, 0]])
