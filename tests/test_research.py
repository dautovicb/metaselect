import json

import pandas as pd
from streamlit.testing.v1 import AppTest

from src import research
from src.meta_dataset import DATA_DIR


def page(name):
    app = AppTest.from_string(f"from app import {name}_page\n{name}_page()", default_timeout=30).run()
    assert not app.exception
    return app


def test_comparison_includes_unique_methods_and_the_current_model():
    summary = research.experiments("summary")
    assert summary.method.is_unique and len(summary) == 19
    current = summary.set_index("method").loc[research.CURRENT]
    splits = research.experiments("per_split")
    assert not splits.duplicated(["method", "task_id", "split_id"]).any()
    picks = splits.loc[splits.method == research.CURRENT]
    assert len(picks) == 160 and picks.dataset_group_id.nunique() == 137
    for metric in ("regret", "top1", "top3", "ndcg"):
        assert abs(picks.groupby("dataset_group_id")[metric].mean().mean() - current[metric]) < 1e-10


def test_recommender_metrics_and_chart_change():
    app = page("recommender")
    assert [m.value for m in app.metric] == ["0.01949", "50.1%", "86.0%", "0.9908"]
    for metric in ("regret", "top1", "top3", "ndcg"):
        app.selectbox[0].select(metric).run()
        assert not app.exception
        spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
        assert spec["layer"][0]["encoding"]["x"]["field"] == metric


def test_dataset_predictions_match_saved_choices_and_keep_incomplete_tasks():
    app = page("dataset")
    rows = app.dataframe[0].value
    assert rows["rank"].tolist() == [1, 2, 3, 4, 5]
    assert "predicted_macro_f1" not in rows
    assert rows.predicted_seconds.gt(0).all()
    picks = app.dataframe[1].value.set_index("method")
    assert picks.loc[research.CURRENT, "recommendation"] == rows.algorithm.iloc[0]
    app.selectbox[3].select(189356).run()
    assert not app.exception
    assert app.metric[2].value == "Unavailable"
    assert app.dataframe[0].value.predicted_seconds.isna().all()
    assert "incomplete" in app.info[0].value


def test_algorithms_count_ties_picks_and_filtered_failures():
    app = page("algorithm")
    assert [m.value for m in app.metric] == ["160", "823", "17"]
    app.selectbox[0].select("Under 1,000").run()
    assert not app.exception and 0 < int(app.metric[0].value) < 160
    table = pd.read_csv(DATA_DIR / "meta_dataset.csv")
    one = table.loc[table.task_id.eq(3)].assign(macro_f1=0.8, rank=range(1, 6))
    summary = research.algorithm_summary(one)
    assert summary.wins.sum() == 5 and summary.picks.sum() == 1


def test_tuning_diagnostics():
    app = page("recommender")
    for label in ("MAE", "Regret", "Top-1"):
        app.selectbox[2].select(label).run()
        assert not app.exception
    app.radio[0].set_value("Grid scores").run()
    assert not app.exception and len(app.get("vega_lite_chart")) == 4
    app.radio[0].set_value("Winner recall").run()
    assert not app.exception and len(app.get("vega_lite_chart")) == 3


def test_ranker_diagnostics_show_rank_metrics_and_winner_counts():
    app = page("recommender")
    app.selectbox[1].select("XGBRanker + Fisher").run()
    assert not app.exception
    assert app.selectbox[2].options == ["Top-1", "Regret"]
    assert "RMSE" not in app.dataframe[0].value
    app.radio[0].set_value("Grid scores").run()
    assert not app.exception and len(app.dataframe[1].value) == 20
    app.radio[0].set_value("Winner recall").run()
    assert not app.exception and len(app.dataframe[1].value) == 20


def test_fisher_shortlists_and_top_three_diagnostics():
    app = page("recommender")
    app.selectbox[1].select("XGBRegressor + Fisher").run()
    app.selectbox[2].select("Top-3").run()
    assert not app.exception
    app.radio[0].set_value("Grid scores").run()
    assert not app.exception and len(app.dataframe[1].value) == 30
    app.radio[0].set_value("Shortlists").run()
    assert not app.exception
    assert len(app.dataframe[1].value) == 7 and len(app.dataframe[2].value) == 35


def test_learning_curves_switch_metrics():
    app = page("recommender")
    for metric in ("regret", "top1", "top3", "macro_recall"):
        app.selectbox[-1].select(metric).run()
        assert not app.exception
        spec = json.loads(app.get("vega_lite_chart")[-1].proto.spec)
        assert spec["layer"][1]["encoding"]["y"]["field"] == metric
