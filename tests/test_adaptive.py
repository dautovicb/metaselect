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
    def score(X, y, categorical, ids):
        calls.append(X.index.tolist())
        return CLOSE

    def repeat(X, *args, **kwargs):
        calls.append(X.index.tolist())
        assert kwargs["expanded"]
        return [.9, .898]

    monkeypatch.setattr(validation, "repeat_scores", score)
    monkeypatch.setattr(validation, "repeat", repeat)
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

    def repeat(X, labels, categorical, links, seed, *, expanded):
        calls.append((seed, expanded, X.index.tolist()))
        return [.60, .95, .5, .5, .5] if expanded else [.8, .75, .5, .5, .5]

    monkeypatch.setattr(validation, "repeat", repeat)
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: training.extend(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    method = next(r for r in app.radio if r.label == "Validation method")
    method.set_value("Five-repeat mean (experimental)").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    run = app.session_state["run"]
    assert 0 < len(training) < len(run["X"])
    assert calls == [(s, s in (211, 307), training) for s in (17, 43, 89, 211, 307)]
    assert run["ranking"].iloc[0].algorithm == "knn"
    assert run["wins"] == 0 and run["extra_fits"] == 50
    assert any("95 validation fits" in text.value for text in app.caption)
    next(r for r in app.radio if r.label == "Validation method").set_value("Conservative").run()
    assert not any("95 validation fits" in text.value for text in app.caption)


def test_mean_order_resolves_close_scores_without_rewriting_estimates():
    initial = np.tile([.89, .90, .88, .86, .87], (3, 1))
    np.testing.assert_array_equal(adaptive.mean_order(initial), [0, 1, 2, 4, 3])
    # a consistent deficit across repeats is evidence against overriding the leader.
    steady = np.tile(initial[0], (5, 1))
    np.testing.assert_array_equal(adaptive.mean_order(steady), [1, 0, 2, 4, 3])
    varied = steady.copy()
    varied[:, 0] = [.85, .95, .88, .90, .90]
    np.testing.assert_array_equal(adaptive.mean_order(varied), [0, 1, 2, 4, 3])
    varied[:, 0] -= .02
    assert adaptive.mean_order(varied)[0] == 1


@pytest.mark.parametrize("method,gap,extra_fits,winner", [
    ("Three-repeat mean with near ties", .005, 0, "logistic_regression"),
    ("Paired recheck", .02, 0, "knn"),
    ("Paired recheck", .005, 50, "knn"),
])
def test_mean_validation_budget_and_holdout_isolation(monkeypatch, method, gap, extra_fits, winner):
    calls, training = [], []

    def repeat(X, y, categorical, ids, *, expanded=False):
        calls.append((X.index.tolist(), expanded))
        return np.tile([.9 - gap, .9, .5, .4, .3], (2 if expanded else 3, 1))

    monkeypatch.setattr(validation, "repeat_scores", repeat)
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: training.extend(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    choice = next(r for r in app.radio if r.label == "Validation method")
    choice.set_value(method + " (experimental)").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    run = app.session_state["run"]
    assert 0 < len(training) < len(run["X"])
    assert calls == [(training, False)] + ([(training, True)] if extra_fits else [])
    assert run["extra_fits"] == extra_fits
    assert run["ranking"].iloc[0].algorithm == winner
    scores = run["ranking"].set_index("algorithm").predicted_macro_f1
    assert scores["logistic_regression"] == pytest.approx(.9 - gap)
