import json

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src import landmark_features
from src.landmark_features import LANDMARK_COLUMNS, _sample_and_folds, extract_landmark_features

STUMP = "landmark_decision_stump"


def test_sampling_and_folds_are_reproducible_and_keep_rare_classes():
    labels = np.repeat([0, 1, 2], [9_000, 1_000, 3])
    sample, folds = _sample_and_folds(labels)
    repeated_sample, repeated_folds = _sample_and_folds(labels)

    np.testing.assert_array_equal(sample, repeated_sample)
    assert len(np.unique(sample)) == 2_000
    sampled_labels = labels[sample]
    assert np.bincount(sampled_labels, minlength=3).tolist() == [1795, 202, 3]
    np.testing.assert_array_equal(
        np.sort(np.concatenate([validation for _, validation in folds])),
        np.arange(len(sample)),
    )
    for (fit, validation), (repeated_fit, repeated_validation) in zip(
        folds, repeated_folds, strict=True
    ):
        np.testing.assert_array_equal(fit, repeated_fit)
        np.testing.assert_array_equal(validation, repeated_validation)
        assert set(fit).isdisjoint(validation)
        assert set(sampled_labels[fit]) == set(sampled_labels[validation]) == {0, 1, 2}


def test_landmarkers_use_all_small_sample_rows_and_score_perfect_signal():
    y = pd.Series(["no", "yes"] * 6, index=range(100, 112))
    X = pd.DataFrame({"signal": [0, 10, 1, 11, 2, 12] * 2}, index=y.index)
    positions, _ = _sample_and_folds(pd.factorize(y)[0])
    np.testing.assert_array_equal(positions, np.arange(len(y)))
    features, diagnostics = extract_landmark_features(X, y)
    repeated, _ = extract_landmark_features(X, y)
    assert list(features) == LANDMARK_COLUMNS
    assert features == repeated == dict.fromkeys(LANDMARK_COLUMNS, 1.0)
    assert diagnostics["failures"] == {}
    assert diagnostics["model_seconds"].keys() == features.keys()
    assert all(value > 0 for value in diagnostics["model_seconds"].values())
    assert diagnostics["elapsed_seconds"] >= sum(diagnostics["model_seconds"].values())


@pytest.mark.parametrize(("labels", "reason"), [
    ([0] * 6, "at least two classes"),
    ([0] * 6 + [1] * 2, "smallest class has 2"),
    (np.repeat(np.arange(667), 3), "within the 2000-row sample"),
])
def test_infeasible_stratification_returns_missing_score_with_reason(labels, reason):
    X = pd.DataFrame({"x": np.arange(len(labels))})
    features, diagnostics = extract_landmark_features(X, pd.Series(labels))
    assert all(np.isnan(score) for score in features.values())
    assert set(diagnostics["failures"]) == set(LANDMARK_COLUMNS)
    assert all(reason in message for message in diagnostics["failures"].values())


def test_rejects_misaligned_predictors_and_labels():
    X = pd.DataFrame({"x": np.arange(6)})
    y = pd.Series([0, 1] * 3, index=X.index[::-1])
    with pytest.raises(ValueError, match="identical row indices"):
        extract_landmark_features(X, y)


def test_preprocessing_and_macro_f1_are_fold_local(monkeypatch):
    from sklearn.metrics import f1_score

    X = pd.DataFrame({
        "number": [0, 1, 2, 3, 4, 100, 101, 102, 103],
        "category": list("abcdefghi"),
    })
    y = pd.Series([0] * 5 + [1] * 4)
    _, folds = _sample_and_folds(y.to_numpy())
    original_predict = Pipeline.predict
    scores = {name: [] for name in LANDMARK_COLUMNS}
    settings = {
        ("DecisionTreeClassifier", 1): "landmark_decision_stump",
        ("DecisionTreeClassifier", 3): "landmark_shallow_tree",
        ("KNeighborsClassifier", 1): "landmark_1nn",
        ("GaussianNB", None): "landmark_naive_bayes",
        ("LinearDiscriminantAnalysis", "svd"): "landmark_lda",
    }

    def predict(model, validation):
        estimator = model[-1]
        params = estimator.get_params()
        name = settings[(type(estimator).__name__,
                         params.get("max_depth", params.get("n_neighbors", params.get("solver"))))]
        if "max_depth" in params:
            assert params["random_state"] == 42
        fit, expected_validation = folds[len(scores[name])]
        np.testing.assert_array_equal(validation.index, expected_validation)
        transform = model[0]
        numeric = transform.named_transformers_["numeric"]
        assert numeric["fill"].statistics_[0] == X.iloc[fit]["number"].median()
        assert ("scale" in numeric.named_steps) == (name == "landmark_1nn")
        if name == "landmark_1nn":
            assert numeric["scale"].mean_[0] == pytest.approx(X.iloc[fit]["number"].mean())
        encoded = transform.transform(validation)
        assert encoded.shape[1] == 1 + len(fit)
        assert not encoded[:, 1:].any()
        predicted = original_predict(model, validation)
        scores[name].append(f1_score(y.iloc[expected_validation], predicted, labels=[0, 1],
                                     average="macro", zero_division=0))
        return predicted

    monkeypatch.setattr(Pipeline, "predict", predict)
    features, diagnostics = extract_landmark_features(X, y)
    assert diagnostics["failures"] == {}
    assert all(len(values) == 3 for values in scores.values())
    assert features == pytest.approx({name: np.mean(values) for name, values in scores.items()})


def test_encoded_width_guard_runs_before_preprocessing(monkeypatch):
    X = pd.DataFrame({"code": np.arange(12)})
    y = pd.Series([0, 1] * 6)

    def unexpected_preprocessing(*args, **kwargs):
        pytest.fail("preprocessing should be skipped when the memory budget is exceeded")

    monkeypatch.setattr(landmark_features, "preprocessing", unexpected_preprocessing)
    features, diagnostics = extract_landmark_features(
        X, y, categorical_columns=["code"], max_memory_bytes=500
    )
    assert all(np.isnan(score) for score in features.values())
    assert set(diagnostics["failures"]) == set(LANDMARK_COLUMNS)
    assert all("8 encoded columns" in reason for reason in diagnostics["failures"].values())


def test_lda_workspace_can_exceed_budget_when_other_models_fit():
    X = pd.DataFrame({"x": np.arange(12), "z": [1, 2, 3] * 4})
    y = pd.Series([0, 1] * 6)
    features, diagnostics = extract_landmark_features(X, y, max_memory_bytes=900)
    assert np.isnan(features["landmark_lda"])
    assert all(np.isfinite(score) for name, score in features.items() if name != "landmark_lda")
    assert list(diagnostics["failures"]) == ["landmark_lda"]
    assert "MemoryError" in diagnostics["failures"]["landmark_lda"]


def test_constant_predictors_leave_undefined_naive_bayes_score_missing():
    X = pd.DataFrame({"constant": [1] * 12})
    features, diagnostics = extract_landmark_features(X, pd.Series([0, 1] * 6))
    assert np.isnan(features["landmark_naive_bayes"])
    assert "FloatingPointError" in diagnostics["failures"]["landmark_naive_bayes"]
    assert np.isfinite(features[STUMP])


def test_one_model_failure_discards_its_partial_score(monkeypatch):
    X = pd.DataFrame({"x": [0, 10, 1, 11, 2, 12] * 2, "z": [1, 2, 3] * 4})
    y = pd.Series([0, 1] * 6)
    original_fit = GaussianNB.fit
    calls = 0

    def fail_second_fold(model, X, y):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("test failure")
        return original_fit(model, X, y)

    monkeypatch.setattr(GaussianNB, "fit", fail_second_fold)
    features, diagnostics = extract_landmark_features(X, y)
    assert calls == 2
    assert np.isnan(features["landmark_naive_bayes"])
    assert all(np.isfinite(score) for name, score in features.items() if name != "landmark_naive_bayes")
    assert diagnostics["failures"] == {"landmark_naive_bayes": "Fold 2: RuntimeError: test failure"}


def test_shared_preparation_failure_marks_all_scores_missing():
    X = pd.DataFrame({"x": np.arange(6)})
    y = pd.Series([0, 1] * 3)
    features, diagnostics = extract_landmark_features(X, y, categorical_columns=["absent"])
    assert all(np.isnan(score) for score in features.values())
    assert diagnostics["failures"].keys() == features.keys()
    assert all("Preprocessing preparation: ValueError: Unknown categorical columns: absent"
               in reason for reason in diagnostics["failures"].values())


@pytest.fixture
def collection(tmp_path):
    from src.benchmark.metadata import digest
    from src.datasets.splits import split_bytes

    rows, hashes = [], []
    for task_id in [1, 2, 3]:
        path = tmp_path / f"split_{task_id}.json"
        data = split_bytes(task_id, 10, np.array([8, 1, 3, 7, 5, 2, 4, 6]),
                           np.array([0, 9]), "stratified_shuffle", "")
        path.write_bytes(data)
        hashes.append({"task_id": task_id, "split_sha256": digest(data)})
        rows.append(dict(task_id=task_id, dataset_id=10, dataset_name="example",
                         split_id="holdout_0", split_file=path.name,
                         split_strategy="stratified_shuffle", split_fallback_reason="",
                         total_n_samples=10, train_rows=8, test_rows=2,
                         categorical_columns='["code"]'))
    pd.DataFrame(rows).to_csv(tmp_path / "dataset_summary.csv", index=False)
    pd.DataFrame(hashes).to_csv(tmp_path / "splits.csv", index=False)
    return tmp_path


def test_benchmark_uses_only_verified_training_positions(collection, monkeypatch):
    from src import datasets

    cache = collection / "openml cache"
    X = pd.DataFrame({"code": np.arange(10)}, index=range(100, 110))
    y = pd.Series([9] + [0, 1] * 4 + [9], index=X.index)

    def load(row, actual_cache):
        assert actual_cache == cache
        return X, y

    def extract(train, labels, *, categorical_columns, max_memory_bytes):
        expected = [8, 1, 3, 7, 5, 2, 4, 6]
        pd.testing.assert_frame_equal(train, X.iloc[expected])
        pd.testing.assert_series_equal(labels, y.iloc[expected])
        assert categorical_columns == ["code"]
        assert max_memory_bytes == 5000
        return dict.fromkeys(LANDMARK_COLUMNS, 0.5), {"failures": {}}

    monkeypatch.setattr(datasets, "load_saved_task", load)
    monkeypatch.setattr(landmark_features, "extract_landmark_features", extract)
    assert landmark_features.benchmark_features(collection, cache, max_memory_bytes=5000) == (3, 0)


@pytest.mark.parametrize("saved_split", [True, False])
def test_benchmark_rejects_split_checksum_mismatch(collection, monkeypatch, saved_split):
    from src import datasets

    path = collection / "split_1.json"
    if saved_split:
        path.write_bytes(b"changed")
    else:
        path.unlink()
    X = pd.DataFrame({"code": np.arange(10)})
    y = pd.Series([0, 1] * 5)

    def load(row, cache):
        if saved_split:
            assert row["task_id"] != "1"
        return X, y

    monkeypatch.setattr(datasets, "load_saved_task", load)
    assert landmark_features.benchmark_features(collection, collection / "cache") == (3, 1)
    features = pd.read_csv(collection / "landmark_features.csv")
    assert features.loc[0, LANDMARK_COLUMNS].isna().all()
    diagnostics = json.loads((collection / "landmark_diagnostics.json").read_text())
    assert "checksum mismatch" in diagnostics[0]["failures"][STUMP]
    assert diagnostics[1]["failures"] == {}


def test_retry_keeps_successful_scores_through_preparation_and_model_failures(collection, monkeypatch):
    def extract(*args):
        scores = dict.fromkeys(LANDMARK_COLUMNS, 0.75)
        scores[STUMP] = np.nan
        return scores, {"failures": {STUMP: "fit failed"}}

    def offline(*args):
        raise ConnectionError("offline")

    def recover(*args):
        scores = dict.fromkeys(LANDMARK_COLUMNS, 0.5)
        scores["landmark_lda"] = np.nan
        return scores, {"failures": {"landmark_lda": "memory limit"}}

    args = (collection, collection / "cache")
    monkeypatch.setattr(landmark_features, "_extract_task", extract)
    assert landmark_features.benchmark_features(*args) == (3, 3)
    monkeypatch.setattr(landmark_features, "_extract_task", offline)
    assert landmark_features.benchmark_features(*args, retry_failed=True) == (3, 3)
    features = pd.read_csv(collection / "landmark_features.csv")
    assert features[STUMP].isna().all()
    assert features[LANDMARK_COLUMNS[1:]].eq(0.75).all().all()

    monkeypatch.setattr(landmark_features, "_extract_task", recover)
    assert landmark_features.benchmark_features(*args, retry_failed=True) == (3, 0)
    features = pd.read_csv(collection / "landmark_features.csv")
    assert features[STUMP].eq(0.5).all()
    assert features["landmark_lda"].eq(0.75).all()
    diagnostics = json.loads((collection / "landmark_diagnostics.json").read_text())
    for entry in diagnostics:
        assert entry["failures"] == {}
        assert entry["retained_after_retry"] == {"landmark_lda": "memory limit"}


def test_benchmark_resume_and_retry_replace_rows(collection, monkeypatch):
    calls = []
    fail_task = True
    interrupted = True

    def extract(directory, cache, row, expected_hash, max_memory_bytes):
        task = int(row["task_id"])
        calls.append(task)
        if task == 1 and fail_task:
            return dict.fromkeys(LANDMARK_COLUMNS, np.nan), {"failures": {STUMP: "test failure"}}
        if task == 2 and interrupted:
            raise KeyboardInterrupt
        return dict.fromkeys(LANDMARK_COLUMNS, 0.75), {"failures": {}}

    monkeypatch.setattr(landmark_features, "_extract_task", extract)
    path = collection / "landmark_features.csv"
    args = (collection, collection / "cache")
    with pytest.raises(KeyboardInterrupt):
        landmark_features.benchmark_features(*args)
    partial = pd.read_csv(path)
    assert partial.task_id.tolist() == [1]
    assert partial[LANDMARK_COLUMNS].isna().all().all()
    # A crash can leave the exported files behind the checkpoint.
    path.unlink()
    interrupted = False
    assert landmark_features.benchmark_features(*args) == (3, 1)
    assert calls == [1, 2, 2, 3]
    assert landmark_features.benchmark_features(*args) == (3, 1)
    assert calls == [1, 2, 2, 3]

    fail_task = False
    assert landmark_features.benchmark_features(*args, retry_failed=True) == (3, 0)
    assert calls == [1, 2, 2, 3, 1]
    features = pd.read_csv(path)
    assert list(features) == ["task_id", "split_id", *LANDMARK_COLUMNS]
    assert features.task_id.tolist() == [1, 2, 3]
    assert (features[LANDMARK_COLUMNS] == 0.75).all().all()
    diagnostics = json.loads((collection / "landmark_diagnostics.json").read_text())
    assert all(entry["failures"] == {} and entry["task_seconds"] >= 0 for entry in diagnostics)
