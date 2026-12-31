import numpy as np
import pandas as pd
import pytest

from src import automl, validation
from src.benchmark import ALGORITHMS
from src.pipelines import CandidatePipeline, build_pipeline


def test_conservative_scores_drop_one_whole_repeat_and_break_ties_by_order():
    trials = np.array([[.9, .8, .5, .6, .7], [.8, .9, .6, .7, .5], [.2, .3, .2, .1, .2]])
    scores = validation.conservative(trials)
    np.testing.assert_allclose(scores, [.8, .8, .5, .6, .5])
    estimates = pd.DataFrame({"algorithm": ALGORITHMS, "estimated_fit_seconds": np.arange(5)})
    ranking = automl.rerank(estimates.iloc[::-1], scores)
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
    prepared = []

    class Inputs:
        def fit_transform(self, x, labels):
            prepared.append(tuple(x.index))
            np.testing.assert_array_equal(y.iloc[x.index].astype(int), labels)
            return x

        def transform(self, x):
            return x

    class Probe:
        def fit(self, x, labels):
            self.fit_rows = x.index

        def predict(self, x):
            assert set(links[x.index]).isdisjoint(links[self.fit_rows])
            assert set(self.fit_rows) | set(x.index) == set(train)
            calls.append(tuple(x.index))
            return np.zeros(len(x), dtype=int)

    monkeypatch.setattr(validation, "preprocessing", lambda *_: Inputs())
    monkeypatch.setattr(CandidatePipeline, "configured_estimator", lambda *_: Probe())
    validation.repeat_scores(X.iloc[train], y.iloc[train], [], data.id.iloc[train])
    assert len(prepared) == 18
    for i, rows in enumerate(prepared):
        assert set(rows) == set(train) - set(calls[i // 2 * 5])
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

    def validate(X, y, categorical, ids, *, timeout):
        assert timeout == 60
        assert X.index.equals(y.index)
        assert "ticket" not in X and ids.name == "ticket"
        assert ids.index.equals(X.index)
        seen.append(X.index.tolist())
        return np.array([[.55, .92, .70, .75, .85], [.55, .90, .70, .75, .90],
                         [.55, .60, .70, .75, .85]])

    seen = []
    monkeypatch.setattr(validation, "repeat_scores", validate)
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
    assert run["wins"] == 2
    assert any("won or tied in 2 of 3" in text.value for text in app.caption)


def test_profiles_keep_first_seen_order_across_wide_blocks_and_categories():
    X = pd.DataFrame(np.zeros((7, 70)), columns=[f"x{i}" for i in range(70)])
    X["x0"] = [0, 1, 0, 0, 0, 0, 0]
    X["x32"] = [0, 0, 1, 0, 0, 0, 1]
    X["x69"] = [0, 0, 0, np.inf, np.nan, 0, 0]
    X["code"] = ["a", "a", "a", 1, "1", "b", "a"]
    X.index = [7, 1, 2, 8, 1, 0, 2]
    np.testing.assert_array_equal(validation.groups(X, ["code"]), [0, 1, 2, 3, 3, 4, 2])


def test_shared_transforms_match_separate_pipelines_with_missing_fold_class():
    links = np.repeat(np.arange(3), 12)
    y = np.tile([0, 2], 18)
    y[1:12:4] = 1  # Only one group contains class 1.
    X = pd.DataFrame({"x": np.tile([np.nan, 1, 0, 4], 9), "code": links, "blank": np.nan})
    expected = np.empty((5, len(y)), dtype=int)
    for fit, held in validation.group_folds(y, links, 3, 17):
        for i, name in enumerate(ALGORITHMS):
            model = build_pipeline(name, categorical_columns=["code"])
            model.fit(X.iloc[fit], y[fit])
            expected[i, held] = model.predict(X.iloc[held])
    scores = [validation.f1_score(y, pred, average="macro") for pred in expected]
    np.testing.assert_array_equal(validation._fold_scores(X, y, links, ["code"], 17, False, ALGORITHMS), scores)


def test_missing_numbers_link_possible_median_matches_in_affected_buckets_only():
    X = pd.DataFrame({"group": ["a"] * 4 + ["b"] * 3, "value": [np.nan, 2, 3, np.inf, 2, 3, 2]})
    np.testing.assert_array_equal(validation.groups(X, ["group"]), [0, 0, 0, 0, 1, 2, 1])
    # An ID connects the first bucket to the two copies in the second one.
    links = validation.groups(X, ["group"], pd.Series(list("abcdafg")))
    assert len(set(links[[0, 1, 2, 3, 4, 6]])) == 1 and links[5] != links[0]


def test_incomplete_columns_still_separate_conflicting_rows():
    X = pd.DataFrame({"x": [np.nan, 1, 2], "z": [1, np.nan, 2]})
    np.testing.assert_array_equal(validation.groups(X, []), [0, 0, 1])


def test_imputation_never_joins_separate_training_and_assessment_groups():
    # Missingness in different columns can lead to the same median-imputed row.
    X = pd.DataFrame({"site": np.repeat(np.arange(15), 6),
                      "a": np.tile([np.nan, 2, 2, 2, 1, 3], 15),
                      "b": np.tile([2, np.nan, 2, 2, 1, 3], 15)})
    labels = np.arange(len(X)) % 2
    links = validation.groups(X, ["site"])
    for train, test in validation.group_folds(labels, links, 5, 41):
        for scale in (False, True):
            pre = validation.preprocessing(X.iloc[train], ["site"], scale)
            known = pre.fit_transform(X.iloc[train])
            held = pre.transform(X.iloc[test])
            assert set(map(tuple, known)).isdisjoint(map(tuple, held))


def test_sparse_missing_values_do_not_merge_distinct_uploads():
    x = np.random.default_rng(41).normal(size=(1000, 10))
    np.fill_diagonal(x, np.nan)
    frame = pd.DataFrame(x, columns=list("abcdefghij"))
    assert len(np.unique(validation.groups(frame, []))) == len(frame)
    data = frame.assign(label=np.arange(len(x)) % 2)
    _, _, train, test, _ = automl.prepare(data, "label", [])
    assert (len(train), len(test)) == (800, 200)


def test_rare_duplicates_keep_groups_and_class_balance(monkeypatch):
    labels = np.arange(9000) % 3
    links = np.arange(len(labels))
    links[-1] = links[2]
    monkeypatch.setattr(validation, "StratifiedGroupKFold", lambda *a, **k: pytest.fail("greedy split"))
    seen = []
    for train, held in validation.group_folds(labels, links, 5, 42):
        assert set(links[train]).isdisjoint(links[held])
        assert np.all(np.abs(np.bincount(labels[held]) - 600) <= 1)
        seen.extend(held)
    assert sorted(seen) == list(range(len(labels)))


def test_parallel_repeats_match_serial_with_groups():
    frame = pd.DataFrame({"x": np.arange(120) // 2, "cat": ["a", "b", "c"] * 40})
    ids = pd.Series(np.arange(120) // 3)
    y = pd.Series(np.arange(120) % 2)
    expected = validation.repeat_scores(frame, y, ["cat"], ids)
    result = validation.repeat_scores(frame, y, ["cat"], ids, timeout=60)
    np.testing.assert_array_equal(result, expected)


def test_validation_workers_stop_at_timeout():
    frame = pd.DataFrame({"x": np.arange(120)})
    with pytest.raises(TimeoutError, match="Validation exceeded"):
        validation.repeat_scores(frame, frame.x % 2, [], timeout=0.001)
