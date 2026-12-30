import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import automl
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import DATA_DIR
from src.meta_evaluation import training_time
from src.meta_evaluation.folds import GROUP


def test_relative_fit_time_respects_reference_and_missing_measurements():
    times = pd.Series([1., 2., 3., 4., 10.], index=ALGORITHMS)
    total, saved = training_time.time_savings(times)
    assert total == 20
    assert saved["xgboost"] == 50
    baseline, saved = training_time.time_savings(times, "random_forest")
    assert baseline == 4
    assert saved["knn"] == 50
    assert saved["random_forest"] == 0
    assert saved["xgboost"] == -150

    for invalid in (0, np.nan, np.inf, -1):
        times["knn"] = invalid
        assert training_time.time_savings(times)[1].isna().all()
        assert training_time.time_savings(times, "knn")[1].isna().all()
        _, saved = training_time.time_savings(times, "xgboost")
        assert np.isnan(saved["knn"]) and saved["random_forest"] == 60


def test_time_predictions_ignore_failed_runs_and_candidate_outcomes():
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    candidates = table.iloc[:5].copy()
    expected = training_time.predict_seconds(table, candidates)
    table.loc[table.status != "ok", "fit_seconds"] = 1e8
    candidates[["fit_seconds", "macro_f1", "elapsed_seconds"]] = 1e9
    actual = training_time.predict_seconds(table, candidates.iloc[::-1])
    np.testing.assert_array_equal(actual, expected[::-1])
    assert np.isfinite(actual).all() and (actual > 0).all()
    with pytest.raises(ValueError, match="positive training times"):
        training_time.predict_seconds(table.assign(fit_seconds=0), candidates)


def test_evaluation_holds_out_whole_families_and_reproduces_report(monkeypatch):
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv").drop(columns="batch_id")
    predict = training_time.predict_seconds
    folds = []

    def check(train, candidates):
        assert set(train[GROUP]).isdisjoint(candidates[GROUP])
        folds.append(candidates.fold.unique().item())
        return predict(train, candidates)

    monkeypatch.setattr(training_time, "predict_seconds", check)
    results, summary = training_time.evaluate(plan, table)
    assert folds == [1, 2, 3, 4, 5]
    assert len(results) == 823
    assert summary.complete_tasks.eq(160).all()
    pd.testing.assert_frame_equal(summary, pd.read_csv(ROOT / "results/training_time/summary.csv"),
                                  rtol=1e-5)


def test_estimate_only_and_reference_change_do_not_train_classifiers(monkeypatch):
    def unexpected(*args):
        pytest.fail("estimate only must not run the classifiers")

    monkeypatch.setattr(automl, "train_models", unexpected)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[1].click().run()
    assert not app.exception
    assert len(app.dataframe) == 1  # CSV preview only
    ranking = (":blue-badge[1 · XGBoost] :gray-badge[2 · Random forest] :gray-badge[3 · KNN] "
               ":gray-badge[4 · Logistic regression] :gray-badge[5 · Decision tree]")
    assert ranking in [item.value for item in app.markdown]
    assert not any("XGBRanker" in c.value or "Best trade-off is" in c.value for c in app.caption)
    assert not app.number_input
    assert "Top recommendation · Best trade-off" in [item.value for item in app.caption]
    assert [item.value for item in app.markdown].count("**XGBoost**") == 1
    charts = [json.loads(chart.proto.spec)["layer"][0]["encoding"] for chart in app.get("vega_lite_chart")]
    assert [chart["x"]["field"] for chart in charts] == ["estimated_fit_seconds"]
    assert sum("macro-F1 ·" in item.value for item in app.markdown) == 2
    monkeypatch.setattr(automl, "rank_algorithms", unexpected)
    assert any("less** than all five" in item.value for item in app.markdown)
    app.selectbox[1].select("xgboost").run()
    assert not app.exception
    assert ranking in [item.value for item in app.markdown]
    assert any("Estimated reference time for XGBoost" in item.value for item in app.markdown)


def test_incomplete_run_can_still_compare_successful_fits(monkeypatch):
    calls = []

    def train(*args):
        calls.append(True)
        for name, seconds in zip(ALGORITHMS, [1, 2, 3, 4, None], strict=True):
            if seconds is None:
                yield name, dict(status="timeout", stage="fit", error="timeout")
            else:
                yield name, dict(status="ok", fit_seconds=seconds, prediction_seconds=0.1,
                                 macro_f1=1., training_labels=["0", "1"],
                                 predictions=dict(y_true=["0", "1"], y_pred=["0", "1"],
                                                  test_positions=args[3][:2]))

    monkeypatch.setattr(automl, "train_models", train)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Measured comparison unavailable" in item.value for item in app.caption)
    app.selectbox[1].select("random_forest").run()
    assert not app.exception and len(calls) == 1
    measured = next(t.value for t in app.dataframe if "fit_seconds" in t.value)
    assert measured.macro_f1.dropna().eq(100).all()
    assert measured.loc[measured.algorithm == "xgboost", "macro_f1"].isna().all()
    estimates = app.session_state["run"]["ranking"].set_index("algorithm")
    assert "predicted_macro_f1" not in measured
    pd.testing.assert_series_equal(measured.set_index("algorithm").estimated_fit_seconds.sort_index(),
                                   estimates.estimated_fit_seconds.sort_index())
    charts = [json.loads(chart.proto.spec)["layer"][0]["encoding"]
              for chart in app.get("vega_lite_chart")[1:3]]
    assert [chart["x"]["field"] for chart in charts] == ["macro_f1", "fit_seconds"]
    assert charts[0]["y"]["sort"] == charts[1]["y"]["sort"]
    assert "XGBoost" not in charts[0]["y"]["sort"]
    comparison = measured.set_index("algorithm")["Training time vs reference"]
    assert comparison["knn"] == "50.0% less"
    assert comparison["xgboost"] == "Unavailable"


def test_measured_fit_savings_compare_top_pick_to_all_five():
    app = AppTest.from_string("""
import pandas as pd
from app import ALGORITHMS, show_times
rows = pd.DataFrame({"algorithm": ALGORITHMS, "fit_seconds": [4, 1, 15, 92, 8]})
show_times(rows, "fit_seconds", None, "xgboost")
""", default_timeout=30).run()
    assert not app.exception
    assert [(m.label, m.value) for m in app.metric] == [
        ("All five fits", "2 min 00 s"), ("XGBoost only", "8.000 s"), ("Fit time saved", "1 min 52 s")
    ]
    assert app.metric[2].delta == "93.3% less"
