import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import adaptive, automl, research, validation
from src.benchmark import ROOT
from src.pipelines import CandidatePipeline

CLOSE = np.array([[.91, .89, .5, .4, .5], [.89, .91, .5, .4, .5], [.90, .90, .5, .4, .5]])


def training(n=60):
    return pd.DataFrame({"x": np.arange(n)}), pd.Series(np.arange(n) % 2)


def test_unanimous_clear_pick_does_not_refit(monkeypatch):
    X, y = training()
    monkeypatch.setattr(validation, "repeat", lambda *a, **kw: pytest.fail("unexpected refit"))
    trials = np.tile([.3, .7, .5, .5, .6], (3, 1))
    result = adaptive.review(X, y, [], None, trials)
    np.testing.assert_array_equal(result.scores, validation.conservative(trials))
    assert not result.extra
    assert adaptive.preferred_order(result, [10, 0, 0, 0, 0])[0] == 1


def test_extra_fold_picks_only_finalists_and_history_only_resolves_near_ties(monkeypatch):
    X, y = training()
    def repeat(x, codes, cat, groups, seed, *, expanded, algorithms):
        assert expanded and seed == 211 and algorithms == ("logistic_regression", "knn")
        return [.9, .896]

    monkeypatch.setattr(validation, "repeat", repeat)
    result = adaptive.review(X, y, [], None, CLOSE)
    assert result.eligible == (0, 1)
    np.testing.assert_allclose(result.scores[:2], [.9, .898])
    assert result.order[0] == 0
    order = adaptive.preferred_order(result, [0, .1, 1, 1, 1])
    np.testing.assert_array_equal(order, [1, 0, 2, 4, 3])
    assert result.order[0] == 0
    # Identical repeat differences have zero standard error, even with a small gap.
    steady = np.tile([.90, .899, .5, .4, .5], (3, 1))
    result = adaptive.review(X, y, [], None, steady)
    assert result.eligible == (0,)


def test_extra_fold_preserves_groups_and_increases_sample_budget(monkeypatch):
    X, y = training(12000)
    seen = []
    class Estimator:
        def fit(self, x, labels):
            self.fit_rows = x[:, 0].astype(int)

        def predict(self, x):
            held = x[:, 0].astype(int)
            assert not set(self.fit_rows // 2).intersection(held // 2)
            seen.extend(held)
            return np.zeros(len(held), dtype=int)

    monkeypatch.setattr(CandidatePipeline, "configured_estimator", lambda *_: Estimator())
    # Use unscaled numbers so the probe can recover input row positions.
    validation.repeat(X, y.to_numpy(), [], np.arange(len(X)) // 2, 211,
                      expanded=True, algorithms=("decision_tree",))
    assert len(seen) == len(set(seen)) == 10000


def test_review_falls_back_for_too_few_groups_and_rejects_bad_inputs():
    X, y = training()
    result = adaptive.review(X, y, [], pd.Series(np.arange(len(y)) % 4), CLOSE)
    np.testing.assert_array_equal(result.scores, validation.conservative(CLOSE))
    assert "Too few" in result.reason
    with pytest.raises(ValueError, match="aligned"):
        adaptive.review(X, y.iloc[::-1], [], None, CLOSE)
    with pytest.raises(ValueError, match="finite"):
        adaptive.review(X, y, [], None, CLOSE * np.nan)


def test_preference_excludes_entire_related_families():
    history = research.recommendation_history()
    sources = pd.read_csv(ROOT / "data" / "screened_history.csv")
    assert len(sources) == 50 and sources.dataset_group_id.nunique() == 46
    family = sources.dataset_group_id.value_counts().idxmax()
    rows = history[history.dataset_group_id == family]
    features = rows.iloc[0].to_dict()
    assert adaptive.historical_preference(rows, features) is None
    features["n_features"] = 999999
    assert adaptive.historical_preference(rows, features, exclude=[family]) is None
    ranks = adaptive.historical_preference(rows, features)
    assert ranks.shape == (5,) and np.isfinite(ranks).all()
    # Repeating one family under another task ID must not double its importance.
    duplicated = pd.concat([rows, rows.iloc[:5].assign(task_id=-1)])
    np.testing.assert_array_equal(adaptive.historical_preference(duplicated, features), ranks)


def test_dashboard_recheck_uses_training_rows_and_reports_extra_fits(monkeypatch):
    calls = []
    def score(X, y, categorical, ids, *, timeout, **kwargs):
        calls.append(X.index.tolist())
        assert timeout == 60
        if not kwargs:
            return CLOSE
        assert kwargs == {"expanded": True, "algorithms": ("logistic_regression", "knn"), "seeds": (211,)}
        return np.array([[.9, .898]])

    monkeypatch.setattr(validation, "repeat_scores", score)
    monkeypatch.setattr(adaptive, "historical_preference", lambda *_: [0, 1, 0, 0, 0])
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: calls.append(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    method = next(r for r in app.radio if r.label == "Validation method")
    assert method.value == "Conservative"
    method.set_value("Recheck close rankings (experimental)").run()
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    run = app.session_state["run"]
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]
    assert len(calls[0]) < len(run["X"])
    assert run["ranking"].iloc[0].algorithm == "knn"
    assert run["extra_fits"] == 10 and "Historical" in run["review"]
    assert any("55 validation fits" in text.value for text in app.caption)


def test_dashboard_five_repeat_mean_keeps_outer_test_rows_out(monkeypatch):
    calls, training = [], []

    def repeat(X, y, categorical, ids, *, expanded=False, timeout):
        assert timeout == 60
        calls.append((expanded, X.index.tolist()))
        if expanded:
            return np.tile([.60, .95, .5, .5, .5], (2, 1))
        return np.tile([.8, .75, .5, .5, .5], (3, 1))

    monkeypatch.setattr(validation, "repeat_scores", repeat)
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: training.extend(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    method = next(r for r in app.radio if r.label == "Validation method")
    method.set_value("Five-repeat mean (experimental)").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    run = app.session_state["run"]
    assert 0 < len(training) < len(run["X"])
    assert calls == [(False, training), (True, training)]
    assert run["ranking"].iloc[0].algorithm == "knn"
    assert run["wins"] == 0 and run["extra_fits"] == 50
    assert any("95 validation fits" in text.value for text in app.caption)
    next(r for r in app.radio if r.label == "Validation method").set_value("Conservative").run()
    assert not any("95 validation fits" in text.value for text in app.caption)


def test_three_repeat_mean_uses_every_initial_score_and_no_extra_fits(monkeypatch):
    calls, training = [], []
    trials = np.array([[.8, .70, .5, .4, .3], [.8, .71, .5, .4, .3], [.8, 1., .5, .4, .3]])

    def repeat(X, y, categorical, ids, *, timeout):
        assert timeout == 60
        calls.append(X.index.tolist())
        return trials

    monkeypatch.setattr(validation, "repeat_scores", repeat)
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: training.extend(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    method = next(r for r in app.radio if r.label == "Validation method")
    assert method.value == "Conservative"
    method.set_value("Three-repeat mean (experimental)").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    run = app.session_state["run"]
    assert 0 < len(training) < len(run["X"]) and calls == [training]
    assert run["extra_fits"] == 0 and run["wins"] == 1
    assert run["ranking"].iloc[0].algorithm == "knn"
    assert run["ranking"].iloc[0].predicted_macro_f1 == pytest.approx(.8033333333)
    assert any("45 validation fits" in text.value for text in app.caption)


def test_dashboard_reuses_training_scores_and_invalidates_on_input_change(monkeypatch):
    calls = []

    def repeat(X, y, categorical, ids, *, timeout):
        calls.append(ids is not None)
        if ids is not None:
            raise TimeoutError("Validation exceeded 60 seconds.")
        return CLOSE

    monkeypatch.setattr(validation, "repeat_scores", repeat)
    monkeypatch.setattr(automl, "train_models", lambda *args: [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.button[0].click().run()
    method = next(r for r in app.radio if r.label == "Validation method")
    method.set_value("Three-repeat mean (experimental)").run()
    app.button[0].click().run()
    assert app.session_state["run"]["validated"] and calls == [False]
    next(s for s in app.selectbox if s.label == "Keep rows together by ID").select("ticket").run()
    app.button[0].click().run()
    assert not app.exception and not app.error and calls == [False, True]
    assert not app.session_state["run"]["validated"]
    assert any("Validation exceeded" in w.value for w in app.warning)


def test_optional_timeout_keeps_initial_ranking(monkeypatch):
    X, y = training()
    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(validation, "repeat_scores", timeout)
    result = adaptive.review(X, y, [], None, CLOSE)
    np.testing.assert_array_equal(result.scores, validation.conservative(CLOSE))
    assert not result.finalists and "timed out" in result.reason


def test_five_fold_option_reports_four_training_groups():
    X, y = training()
    extra, reason = adaptive.extra_scores(X, y, [], pd.Series(np.arange(60) % 4))
    assert extra is None and "initial conservative ranking" in reason
