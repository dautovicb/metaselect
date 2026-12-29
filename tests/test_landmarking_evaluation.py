import numpy as np
import pandas as pd
import pytest

from src.benchmark import ALGORITHMS, ROOT
from src.benchmark.metadata import digest
from src.landmark_features import LANDMARK_COLUMNS
from src.meta_dataset import DATA_DIR, SPLIT
from src.meta_evaluation import candidates, pairwise
from src.meta_evaluation.folds import assign_folds
from src.meta_evaluation.landmarking import (
    BASE_FEATURES,
    _load_benchmark,
    compare,
    join_features,
)
from src.meta_features import FEATURE_COLUMNS
from src.supervised_features import MI_COLUMNS


@pytest.fixture
def experiment():
    plan = assign_folds(pd.DataFrame({
        "task_id": range(1, 8),
        "split_id": "holdout_0",
        "dataset_id": range(11, 18),
        "dataset_group_id": list("aabcdef"),
    }))
    table = plan.drop(columns="fold").merge(pd.DataFrame({"algorithm": ALGORITHMS}), how="cross")
    table["macro_f1"] = [0.9 if task % 5 == ALGORITHMS.index(algorithm) else 0.4
                         for task, algorithm in zip(table.task_id, table.algorithm, strict=True)]
    table["status"] = "ok"
    table.loc[(table.task_id == 7) & table.algorithm.eq(ALGORITHMS[0]), "status"] = "timeout"
    table[FEATURE_COLUMNS] = 1.0
    information, landmarks = plan[SPLIT].copy(), plan[SPLIT].copy()
    information[MI_COLUMNS] = 0.25
    landmarks[LANDMARK_COLUMNS] = np.nan
    landmarks[LANDMARK_COLUMNS[0]] = [0.1, 0.1, 0.25, np.nan, 0.7, 0.9, 0.99]
    return plan, table, information, landmarks


def test_join_keeps_missing_scores_and_ignores_diagnostics(experiment):
    plan, table, information, landmarks = experiment
    joined = join_features(plan, table, information, landmarks.iloc[::-1].assign(seconds=4.2))
    assert len(joined) == len(table)
    assert joined.loc[joined.task_id == 4, LANDMARK_COLUMNS].isna().all().all()
    assert joined.loc[joined.task_id == 7, LANDMARK_COLUMNS[0]].eq(0.99).all()
    assert "seconds" not in joined


@pytest.mark.parametrize("bad_rows", ["missing", "duplicate", "unexpected"])
def test_join_requires_exact_landmark_split_coverage(experiment, bad_rows):
    plan, table, information, landmarks = experiment
    if bad_rows == "missing":
        landmarks = landmarks.iloc[1:]
    elif bad_rows == "duplicate":
        landmarks = pd.concat([landmarks.iloc[1:], landmarks.iloc[[1]]])
    else:
        landmarks.loc[0, "task_id"] = 999
    with pytest.raises(ValueError, match="one landmark feature row per planned split"):
        join_features(plan, table, information, landmarks)


def test_paired_comparison_uses_fold_local_imputation_and_fixed_eligibility(experiment, monkeypatch):
    plan, table, information, landmarks = experiment
    joined = join_features(plan, table, information, landmarks)
    landmark_folds = {"xgb_regressor": [], "weighted_pairwise_rf": []}

    def track_preprocessing(module, method):
        original = module.preprocess

        def preprocess(train, test):
            train_x, test_x = original(train, test)
            if LANDMARK_COLUMNS[0] in train:
                series = train[LANDMARK_COLUMNS[0]]
                median = series.median()
                filled = series.fillna(median)
                expected = (test[LANDMARK_COLUMNS[0]].fillna(median) - filled.mean()) / filled.std(ddof=0)
                np.testing.assert_allclose(test_x[:, len(BASE_FEATURES)], expected)
                assert not test_x[:, -1].any()  # All-missing columns retain their place.
                landmark_folds[method].append(series.eq(0.99).any())
            return train_x, test_x

        monkeypatch.setattr(module, "preprocess", preprocess)

    track_preprocessing(candidates, "xgb_regressor")
    track_preprocessing(pairwise, "weighted_pairwise_rf")
    reports = compare(plan, joined, expected_coverage=(6, 5))
    assert sum(landmark_folds["xgb_regressor"]) == 4
    assert landmark_folds["weighted_pairwise_rf"] == [False] * 5
    assert reports["summary"].tasks.tolist() == [6] * 4
    assert reports["summary"].families.tolist() == [5] * 4
    recalls = reports["winner_recall"].groupby(["method", "variant"])
    assert recalls.recommended.sum().tolist() == [6] * 4
    assert recalls.unique_wins.sum().tolist() == [6] * 4

    for method, results in reports["per_split"].groupby("method"):
        baseline, augmented = [rows for _, rows in results.groupby("variant", sort=False)]
        assert baseline.task_id.tolist() == augmented.task_id.tolist() == list(range(1, 7))
        assert baseline.fold.tolist() == augmented.fold.tolist()
        family_deltas = baseline.regret.to_numpy() - augmented.regret.to_numpy()
        gains = pd.Series(family_deltas).groupby(baseline.dataset_group_id.to_numpy()).mean().to_numpy()
        draws = np.random.default_rng(42).choice(gains, (5000, len(gains))).mean(axis=1)
        paired = reports["comparisons"].set_index("method").loc[method]
        assert paired.regret_saved == pytest.approx(gains.mean())
        assert [paired.ci_low, paired.ci_high] == pytest.approx(np.percentile(draws, [2.5, 97.5]))


@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_rejects_landmarks_unavailable_on_complete_tasks(experiment, missing):
    plan, table, information, landmarks = experiment
    landmarks.loc[landmarks.task_id != 7, LANDMARK_COLUMNS] = missing
    joined = join_features(plan, table, information, landmarks)
    with pytest.raises(ValueError, match="No finite landmark scores"):
        compare(plan, joined, expected_coverage=(6, 5))


def test_weighted_pairwise_baseline_reproduces_published_comparison():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    landmarks = pd.read_csv(DATA_DIR / "landmark_features.csv")
    table = join_features(plan, _load_benchmark(DATA_DIR).drop(columns="batch_id"),
                          pd.read_csv(DATA_DIR / "supervised_features.csv"), landmarks)
    reports = compare(plan, table)
    baseline = "method == 'weighted_pairwise_rf' and variant == 'information'"
    published = pd.read_csv(ROOT / "results/pairwise/summary.csv").query("method == 'weighted_information'")
    metrics = ["regret", "top1", "top3", "ndcg"]
    np.testing.assert_allclose(reports["summary"].query(baseline)[metrics], published[metrics],
                               rtol=0, atol=1e-12)
    published_recall = pd.read_csv(ROOT / "results/pairwise/winner_recall.csv").query(
        "method == 'weighted_information'"
    )
    columns = ["recommended", "unique_wins", "recovered", "recall"]
    actual = reports["winner_recall"].query(baseline)
    pd.testing.assert_frame_equal(actual.set_index("algorithm")[columns],
                                  published_recall.set_index("algorithm")[columns])


def test_load_benchmark_accepts_only_verified_bytes_on_crlf_checkout(tmp_path):
    canonical = b"task_id,split_id\n1,holdout_0\n"
    (tmp_path / "meta_dataset.sha256").write_text(digest(canonical))
    path = tmp_path / "meta_dataset.csv"
    path.write_bytes(canonical.replace(b"\n", b"\r\n"))
    assert _load_benchmark(tmp_path).task_id.tolist() == [1]
    path.write_bytes(path.read_bytes().replace(b"holdout_0", b"holdout_1"))
    with pytest.raises(ValueError, match="published meta-dataset has changed"):
        _load_benchmark(tmp_path)
