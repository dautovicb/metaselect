import pandas as pd
import pytest

from src.benchmark import ROOT, ALGORITHMS
from src.meta_dataset import DATA_DIR, SPLIT
from src.meta_evaluation.folds import assign_folds, check_results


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

@pytest.fixture
def example_results():
    inventory = pd.DataFrame({
        "task_id": [1, 2],
        "split_id": ["holdout_0", "holdout_0"],
        "dataset_id": [101, 102],
        "dataset_group_id": ["A", "B"],
    })

    plan = assign_folds(inventory, n_folds=2)

    candidates = pd.DataFrame({"algorithm": ALGORITHMS})
    table = inventory.merge(candidates, how="cross")

    table["status"] = "ok"
    table["macro_f1"] = 0.85

    return plan, table


def test_complete_results(example_results):
    plan, table = example_results

    valid, issues = check_results(plan, table)

    assert len(valid) == 10
    assert issues.empty


@pytest.mark.parametrize("status, score, reason", [
    ("timeout", None, "timeout"),
    ("error", 0.85, "error"),
    ("ok", None, "missing_score"),
    ("ok", 1.2, "invalid_score"),
    ("ok", -0.1, "invalid_score"),
    (None, 0.85, "missing_status"),
])
def test_invalid_candidate(example_results, status, score, reason):
    plan, table = example_results

    table.loc[0, "status"] = status
    table.loc[0, "macro_f1"] = score

    valid, issues = check_results(plan, table)

    assert len(valid) == 5
    assert set(valid["task_id"]) == {2}
    assert issues["task_id"].tolist() == [1]
    assert issues["reason"].tolist() == [reason]


def test_missing_candidate(example_results):
    plan, table = example_results

    table = table.drop(index=0)

    valid, issues = check_results(plan, table)

    assert len(valid) == 5
    assert set(valid["task_id"]) == {2}
    assert issues["algorithm"].tolist() == [ALGORITHMS[0]]
    assert issues["reason"].tolist() == ["missing_result"]