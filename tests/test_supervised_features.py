import numpy as np
import pandas as pd
import pytest

from src.supervised_features import MI_COLUMNS, FISHER_COLUMNS, extract_supervised_features


def test_information_in_bits_and_bounded_fisher_scores():
    y = pd.Series(["a", "b", "c"] * 4)
    X = pd.DataFrame({"signal": [1, 2, 3] * 4, "constant": [1] * 12})
    result = extract_supervised_features(X, y)
    assert list(result) == MI_COLUMNS + FISHER_COLUMNS
    assert list(result.values()) == pytest.approx(
        [np.log2(3) / 2, np.log2(3), np.log2(3) / 2, 0.5, 0.5, 1]
    )


def test_information_detects_dependence_with_equal_class_means():
    X = pd.DataFrame({"x": np.arange(-50, 51)})
    y = X.x.abs() > 25
    result = extract_supervised_features(X, y)
    assert result["mean_normalized_mutual_information"] > 0.7
    assert result["mean_fisher_score"] == pytest.approx(0)


def test_numeric_codes_and_identifiers():
    X = pd.DataFrame({"code": [10, 10, 20, 20], "id": list("abcd")})
    result = extract_supervised_features(X, pd.Series([1, 1, 0, 0]), categorical_columns=["code"])
    assert result["mean_mutual_information"] == pytest.approx(0.5)
    assert np.isnan(result["mean_fisher_score"])


def test_fisher_uses_class_counts_and_excludes_nonfinite_values():
    X = pd.DataFrame({"x": [0, 2, 3, np.inf, np.nan]})
    result = extract_supervised_features(X, pd.Series([0, 0, 1, 0, 1]))
    assert result["mean_fisher_score"] == pytest.approx(4 / 7)
    assert result["mean_mutual_information"] == pytest.approx(0.970950594 - 0.4)


def test_training_rows_must_align_and_have_labels():
    X = pd.DataFrame({"x": [0, 1]})
    for y in [pd.Series([0, None]), pd.Series([0, 1], index=[1, 0])]:
        with pytest.raises(ValueError, match="training data"):
            extract_supervised_features(X, y)


def test_benchmark_uses_only_verified_training_positions(tmp_path, monkeypatch):
    from src import datasets
    from src.benchmark.metadata import digest
    from src.datasets.splits import split_bytes
    from src.supervised_features import benchmark_features

    X = pd.DataFrame({"x": [0, 0, 1, 1, 0]})
    y = pd.Series([0, 0, 1, 1, 1])
    monkeypatch.setattr(datasets, "load_saved_task", lambda row, cache: (X, y))
    row = dict(task_id=1, dataset_id=2, dataset_name="example", split_id="holdout_0", split_file="split.json",
               split_strategy="stratified_shuffle", split_fallback_reason="",
               total_n_samples=5, train_rows=4, test_rows=1, categorical_columns="[]")
    pd.DataFrame([row]).to_csv(tmp_path / "dataset_summary.csv", index=False)
    raw = split_bytes(1, 2, np.arange(4), np.array([4]), "stratified_shuffle", "")
    (tmp_path / "split.json").write_bytes(raw)
    (tmp_path / "splits.csv").write_text(f"task_id,split_sha256\n1,{digest(raw)}\n")
    result, = benchmark_features(tmp_path, tmp_path)
    assert result["max_mutual_information"] == 1
    assert result["max_fisher_score"] == 1
    (tmp_path / "split.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        list(benchmark_features(tmp_path, tmp_path))
