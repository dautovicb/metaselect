import pandas as pd
import pytest

from src.benchmark import ALGORITHMS
from src.meta_evaluation.portfolios import portfolios


def test_portfolio_selection_uses_training_tasks_only():
    scores = pd.DataFrame([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0.5, 0, 0, 0]],
                          columns=ALGORITHMS)
    subsets, choices, summary = portfolios(scores, pd.Series([1, 2, 2]), pd.Series(["a", "b", "b"]))
    assert len(subsets) == 31
    assert choices[choices["size"] == 1].portfolio.tolist() == ["knn", "logistic_regression"]
    assert summary.iloc[0].oracle_regret == pytest.approx((1 + 0.75) / 2)
    assert summary.iloc[-1].oracle_regret == 0
    assert summary.iloc[-1].tasks_with_winner == 3
