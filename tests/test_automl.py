import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import automl
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import DATA_DIR
from src.meta_features import FEATURE_COLUMNS

REPORT = ROOT / "results/baseline"


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(DATA_DIR / "meta_dataset.csv")


def test_ranking_matches_the_published_held_out_scores(table):
    saved = pd.read_csv(REPORT / "rankings.csv")
    folds = pd.read_csv(REPORT / "folds.csv")
    task = saved["task_id"].iloc[0]
    fold = saved["fold"].iloc[0]
    past = table[table["task_id"].isin(folds.loc[folds["fold"] != fold, "task_id"])]
    features = table[table["task_id"] == task].iloc[0][FEATURE_COLUMNS].astype(float).to_dict()

    result = automl.rank_algorithms(features, past)
    expected = saved[saved["task_id"] == task].sort_values("rank")
    assert result["algorithm"].tolist() == expected["algorithm"].tolist()
    assert np.allclose(result["ranking_score"], expected["ranking_score"], atol=1e-5)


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
    dataframe = st.dataframe
    train_models = automl.train_models

    def record_table(data, *args, **kwargs):
        if list(data.columns[:2]) == ["rank", "algorithm"] and "estimated_fit_seconds" in data:
            events.append("ranking displayed")
        return dataframe(data, *args, **kwargs)

    def record_training(*args, **kwargs):
        events.append("training started")
        return train_models(*args, **kwargs)

    monkeypatch.setattr(st, "dataframe", record_table)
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
