import numpy as np
import pandas as pd
import pytest

from src import automl, validation
from src.benchmark import ALGORITHMS


def test_conservative_scores_drop_one_whole_repeat_and_break_ties_by_order(monkeypatch):
    trials = np.array([[.9, .8, .5, .6, .7], [.8, .9, .6, .7, .5], [.2, .3, .2, .1, .2]])
    scores = validation.conservative(trials)
    np.testing.assert_allclose(scores, [.8, .8, .5, .6, .5])
    monkeypatch.setattr(automl, "predict_seconds", lambda *_: np.arange(5))
    ranking = automl.rank_algorithms({}, None, scores=scores)
    assert ranking.algorithm.tolist() == [ALGORITHMS[i] for i in (0, 1, 3, 2, 4)]
    assert ranking.estimated_fit_seconds.tolist() == [0, 1, 3, 2, 4]


def test_sampling_preserves_rare_classes_and_budget():
    y = np.repeat([0, 1, 2], [6000, 100, 2])
    pos = validation.sample(y, 5000, 17)
    assert len(np.unique(pos)) == 5000
    assert np.bincount(y[pos])[2] == 2
    np.testing.assert_array_equal(pos, validation.sample(y, 5000, 17))


def test_grouped_holdout_and_validation_never_split_linked_rows(monkeypatch):
    data = pd.DataFrame({"id": np.arange(120) // 3, "x": np.arange(120), "y": [0, 1] * 60})
    data.loc[3, "x"] = 2  # link two subjects through a duplicate
    X, y, train, test, _ = automl.prepare(data, "y", [], ids=data.id)
    assert list(X) == ["x"]
    links = validation.groups(X, [], data.id)
    assert len(set(links[:6])) == 1
    assert set(links[train]).isdisjoint(links[test])
    calls = []

    class Probe:
        def fit(self, x, labels):
            self.fit_rows = x.index

        def predict(self, x):
            assert set(links[x.index]).isdisjoint(links[self.fit_rows])
            assert set(self.fit_rows) | set(x.index) == set(train)
            calls.append(tuple(x.index))
            return np.zeros(len(x), dtype=int)

    monkeypatch.setattr(validation, "build_pipeline", lambda *_: Probe())
    validation.scores(X.iloc[train], y.iloc[train], [], data.id.iloc[train])
    assert len(calls) == 45
    assert all(len(set(calls[i:i+5])) == 1 for i in range(0, 45, 5))


def test_group_keys_normalize_inputs_and_reject_missing_ids():
    x = pd.DataFrame({"x": [np.inf, np.nan, 2**24, 2**24 + 1], "z": [1, "1", "b", "b"]})
    a, b, c, d = validation.groups(x, ["z"])
    assert a == b and c == d and a != c
    with pytest.raises(ValueError, match="group ID"):
        validation.groups(x, ["z"], pd.Series(["a", "b", "c", " "]))
    with pytest.raises(ValueError, match="independent groups"):
        automl.prepare(pd.DataFrame({"x": [0, 1] * 30, "y": [0, 0, 1, 1] * 15}), "y", [])


def test_reject_exact_target_codes_including_missing_values():
    y = pd.Series([0, 1, 2, 3] * 10)
    x = pd.DataFrame({"a": y % 2, "b": (y // 2).replace(0, np.nan)})
    validation.check_target(x[["a"]], y)
    with pytest.raises(ValueError, match="encode the target"):
        validation.check_target(x, y)
    with pytest.raises(ValueError, match="encode the target"):
        validation.check_target(pd.DataFrame({"answer": 10 - y}), y)


def test_dashboard_validates_only_training_rows_and_keeps_holdout_out_of_ranking(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from src.benchmark import ROOT

    def validate(X, y, categorical, ids):
        assert X.index.equals(y.index)
        assert "ticket" not in X and ids.name == "ticket"
        assert ids.index.equals(X.index)
        seen.append(X.index.tolist())
        return np.array([.55, .92, .70, .75, .85])

    seen = []
    monkeypatch.setattr(validation, "scores", validate)
    monkeypatch.setattr(automl, "train_models", lambda X, y, train, *args: seen.append(train) or [])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    group = next(box for box in app.selectbox if box.label == "Keep rows together by ID")
    group.select("ticket").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(seen) == 2 and seen[0] == seen[1]
    run = app.session_state["run"]
    assert 0 < len(seen[0]) < len(run["X"])
    assert run["ranking"].iloc[0].algorithm == "knn"
