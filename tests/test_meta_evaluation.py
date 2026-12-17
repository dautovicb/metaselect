import pandas as pd
import pytest

from src.benchmark import ROOT
from src.meta_dataset import DATA_DIR, SPLIT
from src.meta_evaluation.folds import assign_folds


@pytest.fixture
def inventory():
    return pd.read_csv(DATA_DIR / "benchmark_inventory.csv")


def test_saved_folds_are_reproducible(inventory):
    saved = pd.read_csv(ROOT / "reports/meta-evaluation/full/folds.csv")

    shuffled = inventory.sample(frac=1, random_state=42)
    plan = assign_folds(shuffled)

    assert len(plan) == 72
    assert plan["dataset_group_id"].nunique() == 59
    assert set(plan["fold"]) == {1, 2, 3, 4, 5}

    pd.testing.assert_frame_equal(plan, saved)


def test_dataset_rows_stay_together(inventory):
    plan = assign_folds(inventory)
    results = pd.read_csv(DATA_DIR / "meta_dataset.csv")

    rows = results.merge(
        plan[SPLIT + ["dataset_id", "fold"]],
        on=SPLIT + ["dataset_id"],
        how="left",
        validate="many_to_one",
    )

    assert not rows.empty
    assert rows["fold"].notna().all()
    assert rows.groupby("dataset_id")["fold"].nunique().eq(1).all()


def test_no_group_leakage(inventory):
    plan = assign_folds(inventory)

    for fold in range(1, 6):
        train = plan[plan["fold"] != fold]
        test = plan[plan["fold"] == fold]

        train_groups = set(train["dataset_group_id"])
        test_groups = set(test["dataset_group_id"])

        assert train_groups.isdisjoint(test_groups)


def test_not_enough_groups(inventory):
    with pytest.raises(ValueError, match="distinct groups"):
        assign_folds(inventory.head(4), n_folds=5)