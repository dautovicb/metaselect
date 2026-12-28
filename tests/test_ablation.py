import numpy as np
import pandas as pd
import pytest

from src.benchmark import ROOT
from src.meta_evaluation.ablation import GROUPS, MODELS, permutation_regret, shuffled_inputs


def test_shuffle_keeps_tasks_and_candidate_identities_together():
    blocks = np.arange(3 * 5 * 4).reshape(3, 5, 4)
    orders = np.array([[2, 0, 1], [1, 0, 2]])
    shuffled = shuffled_inputs(blocks, [0, 2], orders).reshape(2, 3, 5, 4)
    for repeat, order in zip(shuffled, orders):
        np.testing.assert_array_equal(repeat[..., [0, 2]], blocks[order][..., [0, 2]])
        np.testing.assert_array_equal(repeat[..., [1, 3]], blocks[..., [1, 3]])


def test_permutation_excludes_incomplete_tasks_and_respects_ties():
    rows = pd.DataFrame({
        "task_id": np.repeat([1, 2, 3], 5),
        "dataset_group_id": "shared", "split_id": "test", "fold": 1,
        "macro_f1": [0.25, 1, 0, 0, 0, np.nan, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    })

    class TiedModel:
        def predict(self, inputs):
            assert 2 not in inputs
            return np.zeros(len(inputs))

    inputs = rows[["task_id"]].to_numpy()
    result = permutation_regret(TiedModel(), inputs, rows, ["x"], {"x": ["x"]})
    assert result.task_id.tolist() == [1, 3]
    assert result.x.tolist() == [0.75, 0]


def test_reference_and_group_ablations_reproduce_previous_experiments():
    summary = pd.read_csv(ROOT / "results/ablation/summary.csv")
    previous = pd.read_csv(ROOT / "results/supervised/summary.csv").set_index(["method", "variant"])
    for name, (_, columns) in MODELS.items():
        rows = summary[summary.model == name].set_index("removed")
        assert rows.index.is_unique
        assert set(rows.index[rows.kind == "feature"]) == set(columns)
        assert set(rows.index[rows.kind == "group"]) == {
            group for group, members in GROUPS.items() if set(members) <= set(columns)
        }
        method = "xgb_regressor" if name.startswith("regressor") else "xgb_ranker"
        variant = {"ranker": "baseline", "ranker_fisher": "fisher",
                   "regressor_information": "information"}[name]
        assert rows.loc["none", "regret"] == pytest.approx(previous.loc[(method, variant), "regret"])
        if variant != "baseline":
            assert rows.loc[variant, "regret"] == pytest.approx(previous.loc[(method, "baseline"), "regret"])
        reduced = rows.drop("none")
        np.testing.assert_allclose(reduced.ablation_delta, reduced.regret - rows.loc["none", "regret"], atol=1e-12)
