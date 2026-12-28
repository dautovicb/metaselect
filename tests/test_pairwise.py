import numpy as np
import pandas as pd
import pytest

from src.benchmark import ALGORITHMS, ROOT
from src.meta_evaluation import pairwise


def test_votes_ignore_ties_and_use_absolute_margins(monkeypatch):
    fits = []

    class Forest:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y, sample_weight):
            fits.append((x, y, sample_weight))

        def predict(self, x):
            return np.ones(len(x), dtype=bool)

    monkeypatch.setattr(pairwise, "RandomForestClassifier", Forest)
    x = np.arange(3).reshape(-1, 1)
    scores = np.array([[0.7, 0.7, 0, 0, 0], [0.9, 0.8, 0, 0, 0], [0.2, 0.6, 0, 0, 0]])
    votes = pairwise.pairwise_votes(x, scores, x[:1], weighted=True)
    train, target, weights = fits[0]
    np.testing.assert_array_equal(train, x[1:])
    np.testing.assert_array_equal(target, [True, False])
    np.testing.assert_allclose(weights, [0.1, 0.4])
    # The final three candidates always tie each other and share their votes.
    np.testing.assert_array_equal(votes, [[4, 3, 1, 1, 1]])
    fits.clear()
    pairwise.pairwise_votes(x, scores, x[:1], weighted=False)
    assert all(weights is None for _, _, weights in fits)


def test_unique_winner_recall_ignores_ties():
    scores = pd.DataFrame([[1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], columns=ALGORITHMS)
    choices = pd.Series(["logistic_regression", "logistic_regression", "knn"])
    first, second, *_ = pairwise.winner_recall(scores, choices)
    assert first["unique_wins"] == 2 and first["recall"] == 0.5
    assert second["unique_wins"] == 0 and np.isnan(second["recall"])


def test_saved_results_agree_with_existing_evaluations():
    output = ROOT / "results/pairwise"
    baseline = pd.read_csv(ROOT / "results/baseline/summary.csv")
    single = baseline.query("method == 'single_best' and weighting == 'group_macro'").iloc[0]
    assert pd.read_csv(output / "coverage.csv").iloc[0].oracle_regret == pytest.approx(single.regret)
    previous = pd.read_csv(ROOT / "results/supervised/summary.csv")
    reference = previous.query("method == 'xgb_regressor' and variant == 'information'").iloc[0]
    summary = pd.read_csv(output / "summary.csv").set_index("method")
    assert summary.loc["regressor_information", "regret"] == pytest.approx(reference.regret)
    records = pd.read_csv(output / "per_split.csv")
    assert len(summary) == 7
    assert not records.duplicated(["method", "task_id"]).any()
    for method, rows in records.groupby("method"):
        assert len(rows) == 160 and rows.dataset_group_id.nunique() == 137
        assert summary.loc[method, "regret"] == pytest.approx(rows.groupby("dataset_group_id").regret.mean().mean())
