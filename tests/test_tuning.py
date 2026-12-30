from math import prod

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.meta_evaluation import tuning
from src.meta_evaluation.regression import PARAMETERS
from src.meta_evaluation.folds import GROUP


def test_grid_prefixes_match_independent_fits_and_exclude_outer_family():
    rows = tuning.benchmark()
    inner = rows.loc[rows.fold != 1]
    assert set(rows.loc[rows.fold == 1, GROUP]).isdisjoint(inner[GROUP])
    assert prod(map(len, tuning.GRID.values())) * len(tuning.ROUNDS) == 540
    grid = {key: [tuning.FIXED[key]] for key in tuning.GRID}
    scores = tuning.search(inner, 1, grid)
    for n in tuning.ROUNDS:
        expected = np.empty(len(inner))
        for fold in inner.fold.unique():
            test = inner.fold == fold
            assert set(inner.loc[test, GROUP]).isdisjoint(inner.loc[~test, GROUP])
            x, y, validation = tuning.matrices(inner, fold)
            model = XGBRegressor(**{**PARAMETERS, "n_estimators": n}).fit(x, y)
            expected[test] = model.predict(validation)
        actual = scores.loc[scores.n_estimators.eq(n)].iloc[0]
        assert (actual.rmse, actual.regret) == pytest.approx(tuning.performance(tuning.targets(inner), expected)[:2])


def test_inner_losses_keep_partial_scores_and_give_families_equal_weight():
    rows = pd.DataFrame({"task_id": np.repeat(range(4), 5), GROUP: np.repeat(list("aabc"), 5),
                         "macro_f1": [0., 1., 0., 0., 0.] * 2 + [1., 0., 0., 0., 0.] +
                         [np.nan, 1., 0., 0., 0.]})
    rmse, regret, top1 = tuning.performance(tuning.targets(rows), np.zeros(20))
    assert rmse == pytest.approx(np.sqrt(4/19))
    assert regret == pytest.approx(.5)
    assert top1 == pytest.approx(.5)


def test_saved_choices_and_outer_performance_match_published_experiment():
    def read(name):
        return pd.read_csv(tuning.OUTPUT / f"{name}.csv")

    grid = read("inner_scores")
    selected = read("selected")
    assert grid.groupby("outer_fold").size().tolist() == [540] * 5
    assert not grid.duplicated(["outer_fold", *tuning.FIXED]).any()
    for row in selected.itertuples():
        expected = tuning.FIXED if row.method == "fixed" else tuning.select(
            grid.loc[grid.outer_fold == row.fold], row.method)
        assert expected == {key: getattr(row, key) for key in tuning.FIXED}
    reports = tuning.reports(read("predictions"))
    summary = reports["summary"].set_index("method")
    assert summary.measured.eq(823).all() and summary.tasks.eq(160).all()
    assert summary.families.eq(137).all()
    assert summary.loc["fixed", "regret"] == pytest.approx(0.01690493459685517)
    pd.testing.assert_frame_equal(reports["summary"], read("summary"), atol=1e-7)
    assert read("curves").groupby("fold").size().tolist() == [500] * 5


def test_ranker_metrics_exclude_ties_from_recall_and_weight_families():
    # One unique win per model plus a tied task. Always choose the first model.
    actual = np.vstack([np.eye(5), np.ones(5)])
    rows = pd.DataFrame({"task_id": np.repeat(range(6), 5), GROUP: np.repeat(list("aabcde"), 5),
                         "macro_f1": actual.ravel()})
    recall, regret, top1 = tuning.performance(tuning.targets(rows), np.zeros(30), ranking=True)
    assert recall == pytest.approx(1 / 5)
    assert top1 == pytest.approx(1.5 / 5)
    assert regret == pytest.approx(1 - top1)


def test_ranker_grid_matches_independent_grouped_fits():
    from xgboost import XGBRanker
    from src.meta_evaluation.ranking import RANKER_PARAMETERS

    rows = tuning.benchmark(ranking=True)
    assert len(rows) == 800 and rows.macro_f1.notna().all()
    inner = rows.loc[rows.fold != 1]
    grid = {key: [tuning.FIXED[key]] for key in tuning.GRID}
    scores = tuning.search(inner, 1, grid, ranking=True)
    for n in tuning.ROUNDS:
        expected = np.empty(len(inner))
        for fold in inner.fold.unique():
            test = inner.fold == fold
            x, y, validation = tuning.matrices(inner, fold, ranking=True)
            model = XGBRanker(**{**RANKER_PARAMETERS, "n_estimators": n})
            model.fit(x, y, group=inner.loc[~test].groupby("task_id", sort=False).size().to_numpy())
            expected[test] = model.predict(validation)
        actual = scores.loc[scores.n_estimators.eq(n)].iloc[0]
        assert (actual.macro_recall, actual.regret, actual.top1) == pytest.approx(
            tuning.performance(tuning.targets(inner), expected, ranking=True))


def test_ranker_selection_and_fixed_results():
    def read(name):
        return pd.read_csv(tuning.RANKER_OUTPUT / f"{name}.csv")

    grid = read("inner_scores")
    assert grid.groupby("outer_fold").size().tolist() == [540] * 5
    selected = read("selected")
    for fold, scores in grid.groupby("outer_fold"):
        for method in ("top1", "regret", "macro_recall"):
            choice = selected.loc[(selected.fold == fold) & (selected.method == method)]
            picked = scores.merge(choice, on=list(tuning.FIXED), validate="one_to_one")
            optimum = scores[method].min() if method == "regret" else scores[method].max()
            assert picked[method].item() == pytest.approx(optimum)
    reports = tuning.reports(read("predictions"), ranking=True)
    summary = reports["summary"].set_index("method")
    assert summary.tasks.eq(160).all() and summary.families.eq(137).all()
    assert "rmse" not in summary
    assert summary.loc["fixed", "regret"] == pytest.approx(0.0194870112466956)
    assert summary.loc["fixed", "top1"] == pytest.approx(0.5012165450121654)
    pd.testing.assert_frame_equal(reports["summary"], read("summary"), atol=1e-7)
    assert read("curves").groupby("fold").size().tolist() == [500] * 5


def test_top_three_handles_partial_tasks_ties_and_family_weights():
    # Tied predictions keep the first three algorithms. A tied actual winner counts.
    rows = pd.DataFrame({"task_id": np.repeat(range(4), 5), GROUP: np.repeat(list("aabc"), 5),
                         "macro_f1": [0, 0, 1, 1, 0, 0, 0, 0, 1, 0,
                                      0, 0, 0, 0, 1, 1, 0, 0, 0, np.nan]})
    assert tuning.top_three(tuning.targets(rows), np.zeros(20)) == pytest.approx(.25)


def test_fisher_search_and_shortlists_match_published_results():
    from src.meta_evaluation.shortlists import compare_shortlists

    def read(name):
        return pd.read_csv(tuning.FISHER_OUTPUT / f"{name}.csv")

    grid, selected = read("inner_scores"), read("selected")
    assert grid.groupby("outer_fold").size().tolist() == [540] * 5
    for fold, scores in grid.groupby("outer_fold"):
        for method in tuning.FISHER_METHODS[1:]:
            choice = selected.loc[(selected.fold == fold) & (selected.method == method)]
            picked = scores.merge(choice, on=list(tuning.FIXED), validate="one_to_one")
            optimum = scores[method].min() if method in ("rmse", "regret") else scores[method].max()
            assert picked[method].item() == pytest.approx(optimum)
    rows = tuning.benchmark(fisher=True)
    assert set(tuning.FISHER_COLUMNS).issubset(rows.columns)
    assert not set(tuning.MI_COLUMNS).intersection(rows.columns)
    predictions = read("predictions")
    summary = tuning.reports(predictions, fisher=True)["summary"].set_index("method")
    assert summary.measured.eq(823).all() and summary.tasks.eq(160).all()
    assert summary.loc["fixed", "top3"] == pytest.approx(0.867396593673966)
    assert summary.loc["fixed", "regret"] == pytest.approx(0.02323765203991163)
    reports = compare_shortlists(rows, predictions)
    costs = reports["shortlist_summary"].set_index("method")
    np.testing.assert_allclose(costs.loc[summary.index, "top3"], summary.top3)
    details = reports["shortlists"]
    assert details.shortlist_seconds.between(0, details.all_seconds).all()
    baseline = pd.read_csv(tuning.ROOT / "results/baseline/per_split.csv").query("method == 'most_frequent'")
    check = details.loc[details.method == "most_frequent"].merge(baseline, on=tuning.SPLIT, validate="one_to_one")
    assert len(check) == 160 and check.top3_x.eq(check.top3_y).all()
    assert check["first"].eq(check.recommendation).all()
    pd.testing.assert_frame_equal(reports["shortlist_summary"], read("shortlist_summary"), atol=1e-7)
