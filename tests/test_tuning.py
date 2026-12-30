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
