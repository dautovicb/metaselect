import numpy as np
import pandas as pd
import pytest

from src.meta_features import FEATURE_COLUMNS, extract_meta_features


def test_binary_numeric_statistics():
    X = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 4., 6., 8.]})
    result = extract_meta_features(X, pd.Series([0, 0, 0, 1]))
    assert list(result) == FEATURE_COLUMNS
    assert result["n_samples"] == 4
    assert result["n_features"] == 2
    assert result["numeric_ratio"] == 1
    assert result["dimensionality_ratio"] == 0.5
    assert result["majority_class_ratio"] == 0.75
    assert result["minority_class_ratio"] == 0.25
    assert result["imbalance_ratio"] == 3
    assert result["class_entropy"] == pytest.approx(0.811278124459)
    assert result["mean_absolute_skewness"] == 0
    assert result["mean_absolute_correlation"] == pytest.approx(1)


def test_multiclass_missing_and_categorical():
    X = pd.DataFrame({"num": [1., np.nan, 3., 4., 5., 6.],
                      "cat": pd.Categorical(["a", "b", None, "a", "b", "a"]),
                      "bool": [True, False] * 3})
    y = pd.Series(pd.Categorical(["a", "b", "c"] * 2, categories=["a", "b", "c", "unused"]))
    result = extract_meta_features(X, y)
    assert result["n_classes"] == 3
    assert result["numeric_ratio"] == pytest.approx(1 / 3)
    assert result["missing_ratio"] == pytest.approx(2 / 18)
    assert result["features_with_missing_ratio"] == pytest.approx(2 / 3)
    assert result["max_feature_missing_ratio"] == pytest.approx(1 / 6)
    assert result["imbalance_ratio"] == 1
    assert result["class_entropy"] == pytest.approx(np.log2(3))


@pytest.mark.parametrize("X", [
    pd.DataFrame({"cat": ["x", None, "y", "x"]}),
    pd.DataFrame({"constant": [1.] * 4, "empty": [np.nan] * 4}),
    pd.DataFrame({"infinite": [np.inf, -np.inf, np.nan, np.nan]}),
    pd.DataFrame(index=range(4)),
    pd.DataFrame({"a": pd.Series(dtype=float)}),
    pd.DataFrame({"a": [1.]}),
])
def test_unavailable_statistics_remain_missing(X):
    result = extract_meta_features(X, pd.Series([0] * len(X), dtype=int))
    assert np.isnan(result["mean_absolute_correlation"])
    assert not any(np.isinf(value) for value in result.values())


def test_correlation_ignores_constant_and_undefined_pairs():
    X = pd.DataFrame({"a": [1., 2., 3., np.nan], "b": [2., 4., 6., 8.],
                      "constant": [1.] * 4, "missing": [np.nan] * 4})
    assert extract_meta_features(X, pd.Series([0, 0, 1, 1]))["mean_absolute_correlation"] == pytest.approx(1)


def test_wide_correlation_is_bounded_and_deterministic(monkeypatch):
    original = pd.DataFrame.corr
    widths = []

    def checked_corr(frame, *args, **kwargs):
        widths.append(frame.shape[1])
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", checked_corr)
    X = pd.DataFrame(np.random.default_rng(7).normal(size=(20, 300)))
    y = pd.Series([0, 1] * 10)
    assert extract_meta_features(X, y) == extract_meta_features(X, y)
    assert widths == [100, 100]


def test_invalid_targets_and_indices():
    X = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Missing target"):
        extract_meta_features(X, pd.Series([0, None]))
    with pytest.raises(ValueError, match="indices"):
        extract_meta_features(X, pd.Series([0, 1], index=[1, 0]))


def test_explicit_categorical_override():
    X = pd.DataFrame({"code": [1, 2, 1, 2]})
    result = extract_meta_features(X, pd.Series([0, 1, 0, 1]), categorical_columns=["code"])
    assert result["numeric_ratio"] == 0
    assert np.isnan(result["mean_absolute_skewness"])
    with pytest.raises(ValueError, match="Unknown categorical"):
        extract_meta_features(X, pd.Series([0, 1, 0, 1]), categorical_columns=["absent"])


def test_missingness_amount_and_spread_are_distinct():
    concentrated = pd.DataFrame(np.ones((100, 10)))
    spread = concentrated.copy()
    concentrated.iloc[:, 0] = np.nan
    spread.iloc[:10, :] = np.nan
    y = pd.Series([0, 1] * 50)
    a, b = extract_meta_features(concentrated, y), extract_meta_features(spread, y)
    assert a["missing_ratio"] == b["missing_ratio"] == 0.1
    assert a["features_with_missing_ratio"] == 0.1
    assert b["features_with_missing_ratio"] == 1
