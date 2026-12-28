import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.meta_evaluation import preprocess, evaluate

from src.benchmark import ROOT, ALGORITHMS
from src.meta_dataset import DATA_DIR, SPLIT
from src.meta_evaluation.folds import assign_folds, check_results
from src.meta_evaluation.metrics import split_metrics, summarize
from src.meta_features import FEATURE_COLUMNS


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

def test_hand_calculated_metrics():

    observed = [0.95, 0.93, 0.70, 0.60, 0.50]
    predicted = [0.85, 0.93, 0.70, 0.60, 0.30]

    result = split_metrics(observed, predicted)

    assert result["recommendation"] == "knn"
    assert result["regret"] == pytest.approx(0.02)
    assert result["top1"] == 0
    assert result["top3"] == 1
    assert result["mae"] == pytest.approx(0.06)
    assert result["rmse"] == pytest.approx(0.10)


def test_perfect_prediction():

    scores = [0.95, 0.90, 0.80, 0.70, 0.60]

    result = split_metrics(scores, scores)

    assert result["regret"] == 0
    assert result["top1"] == 1
    assert result["top3"] == 1
    assert result["ndcg"] == pytest.approx(1.0)
    assert result["mae"] == 0
    assert result["rmse"] == 0


def test_tied_winners():

    observed = [0.90, 0.90, 0.70, 0.60, 0.50]
    predicted = [0.80, 0.95, 0.70, 0.60, 0.50]

    result = split_metrics(observed, predicted)

    assert result["regret"] == 0
    assert result["top1"] == 1
    assert result["top3"] == 1
    assert result["ndcg"] == pytest.approx(1.0)


def test_tied_predictions():

    observed = [0.80, 0.90, 0.70, 0.60, 0.50]
    predicted = [0.90, 0.90, 0.70, 0.60, 0.50]

    result = split_metrics(observed, predicted)

    assert result["recommendation"] == ALGORITHMS[0]
    assert result["regret"] == pytest.approx(0.10)
    assert result["top1"] == 0


def test_ranking_only_metrics():

    observed = [0, 0, 0, 1, 0]
    predicted = [5, 4, 3, 2, 1]

    result = split_metrics(
        observed, predicted, predict_scores=False
    )

    assert result["top1"] == 0
    assert result["top3"] == 0
    assert result["ndcg"] == pytest.approx(0.430676558)
    assert "mae" not in result
    assert "rmse" not in result


def test_incomplete_scores():

    observed = [0.90, 0.80, 0.70, 0.60]
    predicted = [0.85, 0.75, 0.65, 0.55]

    with pytest.raises(ValueError):
        split_metrics(observed, predicted)


def test_metric_aggregation():

    data = pd.DataFrame({
        "task_id": [1, 2, 3],
        "dataset_group_id": ["A", "A", "B"],
        "regret": [0.00, 0.02, 0.10],
        "top1": [1, 0, 0],
        "top3": [1, 1, 0],
        "ndcg": [1.0, 0.98, 0.80],
        "mae": [0.0, 0.10, 0.20],
        "rmse": [0.0, 0.10, 0.20],
    })

    summary = summarize(data)

    assert summary.loc["group_macro", "regret"] == pytest.approx(0.055)
    assert summary.loc["task_macro", "regret"] == pytest.approx(0.04)
    assert summary.loc["group_macro", "rmse"] == pytest.approx(0.15)

def test_preprocessing_uses_training_data_only():

    train = [
        [1, np.nan],
        [3, np.nan]
    ]

    test = [
        [np.nan, np.nan],
        [5, 7]
    ]

    x_train, x_test = preprocess(train, test)

    expected_train = [
        [-1, 0],
        [1, 0]
    ]

    expected_test = [
        [0, 0],
        [3, 7]
    ]

    np.testing.assert_allclose(x_train, expected_train)
    np.testing.assert_allclose(x_test, expected_test)

def test_full_evaluation(inventory):

    plan = assign_folds(inventory)

    features = pd.read_csv(DATA_DIR / "meta_features.csv")

    # Synthetic scores with Random Forest as the known winner.
    candidates = pd.DataFrame({
        "algorithm": ALGORITHMS,
        "macro_f1": [0.25, 0.50, 0.00, 1.00, 0.75],
    })

    table = plan.drop(columns="fold").merge(
        features[SPLIT + FEATURE_COLUMNS],
        on=SPLIT
    )

    table = table.merge(candidates, how="cross")

    table["status"] = "ok"

    results, issues = evaluate(
        plan, table, DummyRegressor
    )

    assert issues.empty
    assert len(results) == 72
    assert not results.duplicated(SPLIT).any()

    assert results["recommendation"].eq("random_forest").all()
    assert results["regret"].eq(0).all()

def test_training_uses_only_other_fold(example_results):

    plan, table = example_results

    # Create synthetic meta-features.
    for column in FEATURE_COLUMNS:
        table[column] = 1.0

    # Task 1 favours KNN, task 2 favours Random Forest.
    table["macro_f1"] = 0.0

    task1 = table["task_id"] == 1
    task2 = table["task_id"] == 2

    table.loc[
        task1 & (table["algorithm"] == "knn"),
        "macro_f1"
    ] = 1.0

    table.loc[
        task2 & (table["algorithm"] == "random_forest"),
        "macro_f1"
    ] = 0.8

    results, issues = evaluate(
        plan, table, DummyRegressor, n_folds=2
    )

    picks = results.set_index("task_id")["recommendation"]

    assert issues.empty
    assert picks[1] == "random_forest"
    assert picks[2] == "knn"


def test_empty_test_fold(example_results):

    plan, table = example_results

    # Remove one candidate from the first task.
    table = table.drop(index=0)

    with pytest.raises(
        ValueError, match="No complete test splits"
    ):
        evaluate(plan, table, DummyRegressor, n_folds=2)

def test_modified_fold_plan(example_results):

    plan, table = example_results

    # Modify an existing fold assignment.
    plan.loc[0, "fold"] = 2

    with pytest.raises(
        ValueError, match="Unexpected fold assignments"
    ):
        evaluate(plan, table, DummyRegressor, n_folds=2)


def test_skipped_run_clears_previous_metrics(tmp_path, monkeypatch):
    from src.meta_evaluation import __main__ as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["meta_evaluation"])
    cli.main()
    output = tmp_path / "reports/meta-evaluation/full"
    metrics = [output / name for name in (
        "summary.csv", "per_split.csv", "settings.json",
        "predictions.csv", "score_errors.csv", "rankings.csv",
    )]
    assert all(path.is_file() for path in metrics)

    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    folds = pd.read_csv(output / "folds.csv")
    held_out = folds.loc[folds["fold"] == 1, "task_id"]
    partial = tmp_path / "partial.csv"
    table[~table["task_id"].isin(held_out)].to_csv(partial, index=False)
    monkeypatch.setattr("sys.argv", ["meta_evaluation", "--table", str(partial)])
    cli.main()

    assert not any(path.exists() for path in metrics)
    coverage = pd.read_csv(output / "coverage.csv", index_col="fold")
    assert coverage.loc[1, "complete"] == 0
    assert coverage.loc[1, "excluded"] == len(held_out)


def test_winner_frequencies_and_ties():
    from src.meta_evaluation.strategies import STRATEGIES, make_recommender

    x = np.ones((2, 14))
    scores = np.array([
        [0, 0.8, 0, 0, 0.8],
        [0, 0.1, 0, 0, 0.9],
    ])
    dummy = make_recommender(STRATEGIES["most_frequent"])
    dummy.fit(x, scores)
    # The first tie gives KNN one win. The frequency tie also favours KNN.
    ranking = dummy.predict(x[:1])[0]
    np.testing.assert_allclose(ranking, [0, 0.5, 0, 0, 0.5])
    assert split_metrics(scores[0], ranking)["recommendation"] == "knn"

    baseline = make_recommender(STRATEGIES["single_best"])
    baseline.fit(x, scores)
    assert baseline.predict(x[:1])[0].argmax() == ALGORITHMS.index("xgboost")


def test_forest_learns_winners_with_missing_classes():
    from src.meta_evaluation.strategies import STRATEGIES, make_recommender

    forest = make_recommender(STRATEGIES["random_forest"])
    x = np.repeat([np.zeros(14), np.ones(14)], 10, axis=0)
    scores = np.repeat(np.eye(5)[[1, 4]], 10, axis=0)
    forest.fit(x, scores)
    probabilities = forest.predict(x[[0, -1]])
    np.testing.assert_array_equal(probabilities.argmax(axis=1), [1, 4])
    assert (probabilities[:, [0, 2, 3]] == 0).all()


def test_pilot_recommendations_use_training_splits(tmp_path, monkeypatch):
    from src.meta_evaluation import __main__ as cli

    table = pd.read_csv(DATA_DIR / "meta_dataset.csv").sample(frac=1, random_state=42)
    path = tmp_path / "shuffled.csv"
    table.to_csv(path, index=False)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["meta_evaluation", "--pilot", "--table", str(path)])
    cli.main()

    output = tmp_path / "reports/meta-evaluation/pilot"
    settings = json.loads((output / "settings.json").read_text())
    assert settings["features"] == list(FEATURE_COLUMNS)
    assert len(settings["features"]) == 14
    assert settings["methods"]["random_forest"]["parameters"]["random_state"] == 42

    folds = pd.read_csv(output / "folds.csv")
    results = pd.read_csv(output / "per_split.csv")
    assert len(results) == 50
    ranker = settings["methods"]["xgb_ranker"]
    assert ranker["parameters"]["objective"] == "rank:pairwise"
    assert ranker["parameters"]["random_state"] == 42
    assert ranker["query"] == SPLIT
    rankings = pd.read_csv(output / "rankings.csv")
    assert len(rankings) == 50
    picks = results.loc[results.method == "xgb_ranker"].set_index(SPLIT)
    for key, split in rankings.groupby(SPLIT):
        assert split["rank"].tolist() == [1, 2, 3, 4, 5]
        assert split["ranking_score"].is_monotonic_decreasing
        assert split["recommendation"].eq(split.iloc[0].algorithm).all()
        assert picks.loc[key, "recommendation"] == split.iloc[0].algorithm
    assert not results.duplicated(["method", *SPLIT]).any()
    scores = table.merge(folds, on=SPLIT, validate="many_to_one")
    for fold, held_out in results.groupby("fold"):
        train = scores[scores["fold"] != fold]
        scores_by_split = train.pivot(
            index=SPLIT, columns="algorithm", values="macro_f1"
        )[list(ALGORITHMS)]
        winners = scores_by_split.idxmax(axis=1)
        counts = winners.value_counts().reindex(ALGORITHMS, fill_value=0)
        expected_picks = {
            "single_best": scores_by_split.mean().idxmax(),
            "most_frequent": counts.idxmax(),
        }
        for method, expected in expected_picks.items():
            picks = held_out.loc[held_out["method"] == method, "recommendation"]
            assert len(picks) == folds["fold"].eq(fold).sum()
            assert picks.eq(expected).all()


def test_comparison_is_independent_of_held_out_scores(tmp_path, monkeypatch):
    from src.meta_evaluation import __main__ as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    output = tmp_path / "reports/meta-evaluation/full"
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    path = tmp_path / "scores.csv"
    monkeypatch.setattr("sys.argv", ["meta_evaluation", "--table", str(path)])

    def run():
        table.to_csv(path, index=False)
        cli.main()
        results = pd.read_csv(output / "per_split.csv")
        assert set(results["method"]) == {
            "single_best", "most_frequent", "random_forest", "xgb_regressor", "xgb_ranker"
        }
        assert results.groupby(SPLIT)["method"].nunique().eq(5).all()
        assert len(results) == 5 * 70
        assert results["mae"].notna().equals(results["method"].isin(["single_best", "xgb_regressor"]))
        return results[results["fold"] == 1].set_index(["method", *SPLIT]).sort_index()

    before = run()
    rankings = pd.read_csv(output / "rankings.csv")
    assert len(rankings) == 350
    assert rankings["macro_f1"].notna().all()
    assert rankings["task_id"].nunique() == 70
    assert not rankings["task_id"].isin([167121, 167124]).any()
    predictions = pd.read_csv(output / "predictions.csv")
    errors = pd.read_csv(output / "score_errors.csv").iloc[0]
    assert len(predictions) == 360
    assert predictions["predicted_macro_f1"].notna().all()
    assert errors["measured"] == 358
    assert errors["excluded"] == 2
    residual = predictions["predicted_macro_f1"] - predictions["macro_f1"]
    assert errors["mae"] == pytest.approx(residual.abs().mean())
    assert errors["rmse"] == pytest.approx(np.sqrt((residual ** 2).mean()))
    held_out = before.index.get_level_values("task_id")
    table.loc[table["task_id"].isin(held_out), "macro_f1"] = 0.0
    table["fit_seconds"] = 99999
    after = run()
    updated_rankings = pd.read_csv(output / "rankings.csv")
    held_out_rows = rankings["fold"].eq(1)
    pd.testing.assert_frame_equal(
        rankings.loc[held_out_rows].drop(columns="macro_f1"),
        updated_rankings.loc[held_out_rows].drop(columns="macro_f1"),
    )
    updated = pd.read_csv(output / "predictions.csv")
    test = predictions["fold"].eq(1)
    pd.testing.assert_frame_equal(
        predictions.loc[test].drop(columns="macro_f1"),
        updated.loc[test].drop(columns="macro_f1"),
    )

    pd.testing.assert_series_equal(before["recommendation"], after["recommendation"])
    assert before["regret"].gt(0).any()
    assert after["best_macro_f1"].eq(0).all()
    assert after["regret"].eq(0).all()


def test_regression_uses_successful_rows_and_fixed_identity(example_results, monkeypatch):
    from src.meta_evaluation import regression

    plan, table = example_results
    table[FEATURE_COLUMNS] = 0.0
    table.loc[table.task_id == 2, FEATURE_COLUMNS] = 100.0
    table["fit_seconds"] = 900
    table["macro_f1"] = np.arange(10) / 10
    table.loc[0, "status"] = "timeout"  # Even a numeric failed score is unusable.
    table = table.sample(frac=1, random_state=42)
    fits = []

    class RecordingRegressor:
        def __init__(self, **params):
            assert params["random_state"] == 42

        def fit(self, x, y):
            # Each training fold has constant features. Including the test
            # fold in preprocessing would make these nonzero.
            np.testing.assert_array_equal(x[:, :14], 0)
            fits.append((x[:, 14:], y.to_numpy()))

        def predict(self, x):
            np.testing.assert_array_equal(x[:, 14:], np.eye(5))
            return np.array([0.1, 0.8, 0.8, 0.5, 0.4])

    monkeypatch.setattr(regression, "XGBRegressor", RecordingRegressor)
    predictions, metrics = regression.evaluate_regression(plan, table, n_folds=2)
    assert len(fits) == 2
    np.testing.assert_array_equal(fits[0][0], np.eye(5))
    np.testing.assert_allclose(fits[0][1], np.arange(5, 10) / 10)
    np.testing.assert_array_equal(fits[1][0], np.eye(5)[1:])
    np.testing.assert_allclose(fits[1][1], np.arange(1, 5) / 10)
    assert predictions["macro_f1"].isna().sum() == 1
    assert metrics["task_id"].tolist() == [2]
    assert metrics.iloc[0]["regret"] == pytest.approx(0.3)
    for _, split in predictions.groupby(SPLIT):
        assert split["rank"].tolist() == [1, 2, 3, 4, 5]
        assert split["algorithm"].tolist() == [ALGORITHMS[i] for i in (1, 2, 3, 4, 0)]
        assert split["recommendation"].eq("knn").all()


def test_regression_predicts_missing_candidate(example_results):
    from src.meta_evaluation.regression import evaluate_regression

    plan, table = example_results
    table[FEATURE_COLUMNS] = 1.0
    predictions, metrics = evaluate_regression(plan, table.drop(index=1), n_folds=2)
    assert len(predictions) == 10
    assert metrics["task_id"].tolist() == [2]
    missing = predictions[predictions["macro_f1"].isna()]
    assert missing["algorithm"].tolist() == ["knn"]
    assert missing["predicted_macro_f1"].iloc[0] == pytest.approx(0.85)


def test_ranker_queries_are_splits_even_with_shared_tasks_and_families(example_results, monkeypatch):
    from src.meta_evaluation import ranking

    _, table = example_results
    first = table[table.task_id == 1]
    table = pd.concat([
        table,
        first.assign(split_id="holdout_1"),
        first.assign(task_id=3, dataset_id=103),
        first.assign(task_id=4, dataset_id=104),
    ], ignore_index=True)
    table[FEATURE_COLUMNS] = 0.0
    table.loc[table.task_id == 2, FEATURE_COLUMNS] = 100.0
    table["macro_f1"] = np.arange(len(table)) / len(table)
    table.loc[table.index[-1], "status"] = "timeout"
    plan = assign_folds(table.drop_duplicates(SPLIT), n_folds=2)
    fits = []

    class RecordingRanker:
        def __init__(self, **params):
            assert params["objective"] == "rank:pairwise"

        def fit(self, x, y, *, group):
            # All training tasks in this fold have identical features.
            np.testing.assert_array_equal(x[:, :14], 0)
            np.testing.assert_array_equal(x[:, 14:], np.tile(np.eye(5), (len(group), 1)))
            fits.append((list(group), y.to_numpy()))

        def predict(self, x):
            return np.tile([-1, 2, 2, 0, 1], len(x) // 5)

    monkeypatch.setattr(ranking, "XGBRanker", RecordingRanker)
    rankings, metrics = ranking.evaluate_ranking(
        plan, table.sample(frac=1, random_state=7), n_folds=2
    )
    assert len(fits) == 2
    assert fits[0][0] == [5]
    assert fits[1][0] == [5, 5, 5]
    np.testing.assert_allclose(fits[0][1], np.arange(5, 10) / 25)
    np.testing.assert_allclose(fits[1][1], np.r_[0:5, 10:20] / 25)
    assert len(metrics) == 4
    assert not {"mae", "rmse"}.intersection(metrics)
    assert metrics["recommendation"].eq("knn").all()
    assert metrics["regret"].to_numpy() == pytest.approx(3 / 25)
    for _, split in rankings.groupby(SPLIT):
        assert split.algorithm.tolist() == [ALGORITHMS[i] for i in (1, 2, 4, 3, 0)]


def test_ranker_rejects_incomplete_fold_and_inconsistent_features(example_results):
    from src.meta_evaluation.ranking import evaluate_ranking

    plan, table = example_results
    table[FEATURE_COLUMNS] = 0.0
    with pytest.raises(ValueError, match="No complete test splits"):
        evaluate_ranking(plan, table.drop(index=0), n_folds=2)
    table.loc[0, FEATURE_COLUMNS[0]] = 1.0
    with pytest.raises(ValueError, match="Inconsistent meta-features"):
        evaluate_ranking(plan, table, n_folds=2)


def test_expanded_evaluation_matches_held_out_scores(tmp_path, monkeypatch):
    from src.meta_evaluation import __main__ as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["meta_evaluation", "--expanded"])
    cli.main()
    reports = tmp_path / "reports/meta-evaluation"
    output = reports / "expanded"
    assert list(reports.iterdir()) == [output]
    table = pd.read_csv(ROOT / "data/tabzilla/meta_dataset.csv")
    settings = json.loads((output / "settings.json").read_text())
    baseline = json.loads((ROOT / "reports/meta-evaluation/full/settings.json").read_text())
    assert settings["methods"] == baseline["methods"]
    assert settings["features"] == baseline["features"]
    assert settings["benchmark_batches"] == sorted(table.batch_id.unique())

    folds = pd.read_csv(output / "folds.csv")
    assert folds.dataset_group_id.nunique() == 145
    assert folds.groupby("dataset_group_id").fold.nunique().eq(1).all()
    assert folds.fold.nunique() == 5
    scores = table.pivot(index="task_id", columns="algorithm", values="macro_f1")
    complete = scores[list(ALGORITHMS)].dropna()
    assert len(complete) == 160
    results = pd.read_csv(output / "per_split.csv")
    assert set(results.method) == set(baseline["methods"])
    assert len(results) == 800
    assert not results.duplicated(["method", "task_id"]).any()
    assert set(results.task_id) == set(complete.index)
    assert results.dataset_group_id.nunique() == 137
    for row in results.itertuples():
        actual = complete.loc[row.task_id]
        assert row.regret == pytest.approx(actual.max() - actual[row.recommendation])
        assert row.top1 == int(actual.max() == actual[row.recommendation])

    for fold, tasks in folds.groupby("fold"):
        held_out = results[results.fold == fold]
        assert set(held_out.task_id) == set(tasks.task_id) & set(complete.index)
        train = complete[~complete.index.isin(tasks.task_id)]
        picks = {"single_best": train.mean().idxmax(),
                 "most_frequent": train.idxmax(axis=1).value_counts().reindex(ALGORITHMS).idxmax()}
        for method, pick in picks.items():
            assert held_out.loc[held_out.method == method, "recommendation"].eq(pick).all()

    rankings = pd.read_csv(output / "rankings.csv")
    predictions = pd.read_csv(output / "predictions.csv")
    assert len(rankings) == 800 and set(rankings.task_id) == set(complete.index)
    assert len(predictions) == 840 and predictions.macro_f1.count() == 823
    assert predictions.predicted_macro_f1.notna().all()
    assert len(pd.read_csv(output / "exclusions.csv")) == 17


def test_expanded_rejects_unverified_table(tmp_path, monkeypatch):
    from src.meta_evaluation import __main__ as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    data = ROOT / "data/tabzilla"
    monkeypatch.setattr(cli, "EXPANDED", tmp_path)
    (tmp_path / "benchmark_inventory.csv").write_bytes((data / "benchmark_inventory.csv").read_bytes())
    original = (data / "meta_dataset.csv").read_text()
    batches = pd.read_csv(data / "meta_dataset.csv").batch_id.unique()
    (tmp_path / "meta_dataset.csv").write_text(original.replace(batches[0], batches[1], 1))
    monkeypatch.setattr("sys.argv", ["meta_evaluation", "--expanded"])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path / "reports").exists()
