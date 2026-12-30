import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import automl
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import DATA_DIR
from src.meta_evaluation.ranking import evaluate_ranking
from src.meta_evaluation.regression import evaluate_regression
from src.supervised_features import FISHER_COLUMNS, MI_COLUMNS, extract_supervised_features

REPORT = ROOT / "results/baseline"


@pytest.fixture(scope="module")
def table():
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv").drop(columns="batch_id")
    info = pd.read_csv(DATA_DIR / "supervised_features.csv")
    return table.merge(info, on=["task_id", "split_id"], validate="many_to_one")


def test_fisher_order_and_mi_scores_match_held_out_models(table):
    folds = pd.read_csv(REPORT / "folds.csv")
    ranks, _ = evaluate_ranking(folds, table, feature_columns=automl.RANK_COLUMNS)
    predictions, _ = evaluate_regression(folds, table, feature_columns=automl.QUALITY_COLUMNS)
    for fold in range(1, 6):
        task = ranks.loc[ranks.fold == fold, "task_id"].iloc[0]
        past = table[table.task_id.isin(folds.loc[folds.fold != fold, "task_id"])]
        features = table[table.task_id == task].iloc[0][automl.UPLOAD_COLUMNS].to_dict()
        result = automl.rank_algorithms(features, past)
        expected = ranks[ranks.task_id == task].sort_values("rank")
        assert result.algorithm.tolist() == expected.algorithm.tolist()
        scores = predictions.loc[predictions.task_id == task].set_index("algorithm").predicted_macro_f1
        np.testing.assert_allclose(result.predicted_macro_f1, scores.loc[result.algorithm].clip(0, 1))


def test_prepare_uses_training_rows_for_information():
    data = pd.DataFrame({"x": range(100), "code": [1, 2, 3, 4] * 25, "y": ["a", "b"] * 50})
    X, y, train, _, features = automl.prepare(data, "y", ["code"])
    expected = extract_supervised_features(X.iloc[train], y.iloc[train], categorical_columns=["code"])
    assert all(features[key] == expected[key] for key in MI_COLUMNS + FISHER_COLUMNS)
    assert set(features) == set(automl.UPLOAD_COLUMNS)


def test_higher_card_estimate_does_not_override_ranker():
    ranking = pd.DataFrame({"algorithm": list("abc"), "predicted_macro_f1": [.80, .85, .76],
                            "estimated_fit_seconds": [3, 2, 1]})
    best, fastest, tradeoff = automl.recommendations(ranking)
    assert (best.algorithm, fastest.algorithm, tradeoff.algorithm) == ("a", "c", "b")


def test_tradeoff_uses_inclusive_percentage_points_and_breaks_time_ties_by_rank():
    ranking = pd.DataFrame({"algorithm": list("abcd"), "predicted_macro_f1": [.91, .89, .88, .85],
                            "estimated_fit_seconds": [4, 2, 2, 1]})
    for tolerance, expected in [(0, "a"), (2, "b"), (4, "b"), (6, "d")]:
        best, fastest, tradeoff = automl.recommendations(ranking, tolerance)
        assert (best.algorithm, fastest.algorithm, tradeoff.algorithm) == ("a", "d", expected)
    with pytest.raises(ValueError, match="Tolerance"):
        automl.recommendations(ranking, -1)


def test_prepare_drops_missing_targets_and_rejects_numeric_targets():
    data = pd.DataFrame({"x": range(100), "id": range(100), "y": ["a", "b"] * 49 + [None, None]})
    X, y, train, test, features = automl.prepare(data, "y", [], ["id"])
    assert (len(X), list(X), features["n_samples"], len(test)) == (98, ["x"], len(train), 20)
    with pytest.raises(ValueError, match="classes"):
        automl.prepare(data, "x", [])


def test_timeout_keeps_a_row_without_a_score():
    ranking = pd.DataFrame({"algorithm": ALGORITHMS, "rank": range(1, 6)})
    outcomes = {name: {"status": "timeout"} for name in ALGORITHMS}
    result = automl.compare(outcomes, ranking)
    assert len(result) == 5 and result["macro_f1"].isna().all()


def test_error_rate_counts_missing_values():
    values = pd.Series(["a", "a", "b", None])
    result = automl.error_rate(values, pd.Series([True, False, False, True]))
    assert result["rows"].sum() == 4
    assert result.set_index("value").loc["a", "error_rate"] == 0.5


def test_error_rate_sorts_number_codes():
    values = pd.Series([3, 3, 3, 1, 2, 2])
    assert automl.error_rate(values, values.eq(1))["value"].tolist() == ["1", "2", "3"]


def test_example_runs_from_upload_page_to_error_analysis(monkeypatch):
    events = []
    markdown = st.markdown
    train_models = automl.train_models

    def record_ranking(body, *args, **kwargs):
        if str(body).startswith(":blue-badge[1 ·"):
            events.append("ranking displayed")
        return markdown(body, *args, **kwargs)

    def record_training(*args, **kwargs):
        events.append("training started")
        return train_models(*args, **kwargs)

    monkeypatch.setattr(st, "markdown", record_ranking)
    monkeypatch.setattr(automl, "train_models", record_training)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert app.title[0].value == "Upload"
    settings = app.expander[0]
    assert settings.label == "Advanced settings"
    assert [widget.label for widget in settings.multiselect] == [
        "Ignore columns (IDs, names)", "Treat as categorical (optional)"
    ]
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert events == ["ranking displayed", "training started"]
    assert [item.value for item in app.subheader] == [
        "MetaSelect’s recommended ranking", "Measured performance on your test data", "Error analysis"
    ]
    app.run()
    assert not app.exception and events == ["ranking displayed", "training started", "ranking displayed"]


def test_upload_may_have_a_column_called_actual():
    data = pd.DataFrame({"actual": range(40), "y": ["a", "b"] * 20})
    X, y, train, test, _ = automl.prepare(data, "y", [])
    name, result = next(automl.train_models(X, y, train, test, [], 60))
    rows = automl.answers(result)
    assert (name, result["status"]) == ("logistic_regression", "ok")
    assert rows["actual"].tolist() == y.iloc[test].tolist()
    assert "actual (input)" in rows.join(X, suffixes=("", " (input)"))


def test_switching_examples_sets_target_and_clears_previous_results(monkeypatch):
    rank = automl.rank_algorithms

    def rank_without_miniboone(features, history):
        assert "openml_41150" not in history.dataset_group_id.values
        return rank(features, history)

    monkeypatch.setattr(automl, "rank_algorithms", rank_without_miniboone)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert app.selectbox[0].value == "survived"
    app.radio[0].set_value("MiniBooNE").run()
    assert app.selectbox[0].value == "signal"
    app.button[1].click().run()
    assert not app.exception
    run = app.session_state["run"]
    assert run["X"].shape == (130064, 50)
    assert run["features"]["n_classes"] == 2
    assert len(run["ranking"]) == 5
    app.radio[0].set_value("Titanic").run()
    assert not app.exception and app.selectbox[0].value == "survived"
    assert not app.subheader
