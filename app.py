"""MetaSelect dashboard. Run with: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import adaptive, automl, research, validation
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import SPLIT
from src.meta_evaluation.training_time import time_savings

EXAMPLES = {
    "Titanic": ("titanic.csv", "survived"),
    "MiniBooNE": ("miniboone.csv.gz", "signal"),
}
TIMEOUT = 60
RECHECK = "Recheck close rankings (experimental)"
MEAN_THREE = "Three-repeat mean (experimental)"
MEAN_FIVE = "Five-repeat mean (experimental)"
BLUE, GRAY = "#338ced", "#9c9c9c"
MODEL_NAMES = {"xgboost": "XGBoost", "knn": "KNN", "logistic_regression": "Logistic regression",
               "random_forest": "Random forest", "decision_tree": "Decision tree"}
METRICS = {"regret": "Mean regret (lower is better)", "top1": "Top-1 (higher is better)",
           "top3": "Top-3 (higher is better)", "ndcg": "NDCG (higher is better)"}


@st.cache_data
def read(path):
    return pd.read_csv(path)


@st.cache_data
def recommendation_history():
    return research.recommendation_history()


def bars(data, value, name, title):
    """Draw labelled horizontal bars."""
    base = alt.Chart(data).encode(
        x=alt.X(value, type="quantitative", title=title),
        y=alt.Y(name, type="nominal", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[name, alt.Tooltip(value, type="quantitative", format=".4f")],
    )
    marks = base.mark_bar(size=18, cornerRadiusEnd=4, color=BLUE)
    # gray text stays readable on both the light and dark theme.
    text = base.mark_text(align="left", dx=5, color="#808080").encode(
        text=alt.Text(value, type="quantitative", format=".3~f"))
    st.altair_chart((marks + text).properties(height=alt.Step(32)), width="stretch")


def time_chart(data, detail):
    """Compare macro-F1 with training time on a log scale."""
    base = alt.Chart(data).encode(
        x=alt.X("fit_seconds:Q", scale=alt.Scale(type="log"), title="Training seconds (log scale)"),
        y=alt.Y("macro_f1:Q", scale=alt.Scale(zero=False, padding=20), title="Macro-F1", axis=alt.Axis(format=".0%")),
        tooltip=[detail, "algorithm", alt.Tooltip("macro_f1:Q", format=".1%"),
                 alt.Tooltip("fit_seconds:Q", format=".3f")],
    )
    return base


# ---------- upload page ----------

def duration(seconds):
    if seconds < 60:
        return f"{seconds:.3f} s"
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes} min {remainder:02d} s"


def show_times(rows, column, reference, recommended):
    estimated = column == "estimated_fit_seconds"
    label = "Estimated" if estimated else "Measured"
    seconds = rows.set_index("algorithm")[column]
    baseline, savings = time_savings(seconds, reference)
    against = MODEL_NAMES.get(reference, "all five models in sequence")
    if pd.isna(baseline):
        st.caption(f"{label} comparison unavailable because fit time is missing for the reference.")
    elif not estimated and reference is None:
        selected = seconds[recommended]
        all_fits, one_fit, saved = st.columns(3)
        all_fits.metric("All five fits", duration(baseline), border=True)
        one_fit.metric(f"{MODEL_NAMES[recommended]} only", duration(selected), border=True)
        saved.metric("Fit time saved", duration(baseline - selected),
                     delta=f"{savings[recommended]:.1f}% less", delta_arrow="off", border=True)
    else:
        delta = savings[recommended]
        if pd.isna(delta) or recommended == reference:
            st.write(f"{label} reference time for {against} · {baseline:.3f} s")
        elif abs(delta) < 0.05:
            st.write(f"**{MODEL_NAMES[recommended]}** · {label.lower()} training time is about the same "
                     f"as {against} ({baseline:.3f} s).")
        else:
            st.write(f"**{MODEL_NAMES[recommended]}** · {label.lower()} training time is "
                     f"**{relative_time(delta)}** than {against} ({baseline:.3f} s).")
    if estimated:
        return

    display = rows.copy()
    for key in ("macro_f1", "accuracy"):
        if key in display:
            display[key] = display[key] * 100
    display["Training time vs reference"] = display["algorithm"].map(savings).map(relative_time)
    st.dataframe(display, hide_index=True, column_config={
        "macro_f1": st.column_config.NumberColumn("Measured macro-F1", format="%.1f%%"),
        "accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f%%"),
        "estimated_fit_seconds": st.column_config.NumberColumn("Estimated fit (s)", format="%.3f"),
        "fit_seconds": st.column_config.NumberColumn("Measured fit (s)", format="%.3f"),
    })


def relative_time(percent):
    if pd.isna(percent):
        return "Unavailable"
    if abs(percent) < 0.05:
        return "About the same"
    amount = ">99.9" if percent >= 99.95 else f"{abs(percent):,.1f}"
    return f"{amount}% {'less' if percent > 0 else 'more'}"


def performance_charts(rows, score, seconds, *, aggregate=False):
    """Keep the same classifier order across both axes, even for tied values."""
    data = rows.copy()
    data["Model"] = data.algorithm.map(MODEL_NAMES)
    score_title = "Measured macro-F1"
    time_title = "Measured fit time"
    if aggregate:
        score_title, time_title = "Mean macro-F1", "Median fit time"
    base = alt.Chart(data).encode(
        y=alt.Y("Model:N", sort=data.Model.tolist(), title=None, axis=alt.Axis(labelLimit=150)),
        tooltip=["Model:N", alt.Tooltip(score, type="quantitative", title=score_title, format=".1%"),
                 alt.Tooltip(seconds, type="quantitative", title=time_title + " (s)", format=".3f")],
    )
    left, right = st.columns(2)
    for column, field, title, color, fmt, axis_fmt in (
        (left, score, score_title + " · higher is better", BLUE, ".1%", ".0%"),
        (right, seconds, time_title + " (s) · lower is better", "#0ea58c", ".3f", "~g"),
    ):
        scale = alt.Scale(domain=[0, 1]) if field == score else alt.Scale(zero=True)
        chart = base.encode(x=alt.X(field, type="quantitative", scale=scale, title=None,
                                    axis=alt.Axis(format=axis_fmt, tickCount=5)))
        marks = chart.mark_bar(size=17, cornerRadiusEnd=4, color=color)
        labels = chart.mark_text(align="left", dx=5, color="#888888", fontSize=12).encode(
            text=alt.Text(field, type="quantitative", format=fmt))
        column.altair_chart((marks + labels).properties(title=title, height=alt.Step(34),
                                                       padding={"right": 60}), width="stretch")


def validated_ranking(X, y, categorical, ids, features, table, method, use_history, trials):
    """All selection evidence comes from training rows and optional independent history."""
    evidence = validation.conservative(trials)
    note, extra_fits, order = "", 0, None
    if method == MEAN_THREE:
        evidence = trials.mean(axis=0)
        note = "Averaged all three validation repeats with equal weight."
    elif method == MEAN_FIVE:
        extra, note = adaptive.extra_scores(X, y, categorical, ids, timeout=TIMEOUT)
        if extra is not None:
            evidence = np.vstack((trials, extra)).mean(axis=0)
            extra_fits = 5 * len(ALGORITHMS) * len(extra)
            note = "Averaged three three-fold repeats and two five-fold repeats with equal weight."
    elif method == RECHECK:
        result = adaptive.review(X, y, categorical, ids, trials, timeout=TIMEOUT)
        evidence, note = result.scores, result.reason
        extra_fits = 5 * len(result.finalists)
        preference = None
        if result.finalists:
            names = ", ".join(MODEL_NAMES[name] for name in result.finalists)
            note += f" for {names}. These finalists rank ahead of the other candidates."
        if use_history and len(result.eligible) > 1:
            preference = adaptive.historical_preference(table, features)
            if preference is None:
                note += " No eligible historical tasks."
            else:
                note += " Historical ranks decided the order of the close leaders."
        order = adaptive.preferred_order(result, preference)
    ranking = automl.rank_algorithms(features, table, scores=evidence)
    if order is not None:
        names = [ALGORITHMS[i] for i in order]
        ranking = ranking.set_index("algorithm").loc[names].reset_index()
        ranking["rank"] = np.arange(1, len(names) + 1)
    pick = ALGORITHMS.index(ranking.iloc[0].algorithm)
    wins = int(np.sum(trials[:, pick] == trials.max(axis=1)))
    return ranking, wins, extra_fits, note


def show_ranking(run, table, reference):
    st.subheader("MetaSelect’s recommended ranking")
    if run["validated"]:
        fits = 45 + run["extra_fits"]
        st.caption(f"The recommended classifier won or tied in {run['wins']} of {len(validation.SEEDS)} "
                   f"initial validation repeats. Fit-time comparisons exclude the {fits} validation fits.")
        if run["review"]:
            st.caption(run["review"])
    elif run["review"]:
        st.warning(run["review"])
    else:
        st.caption("Fast estimate from benchmark history. No candidate validation fits.")
    rows = run["ranking"]
    badges = []
    for row in rows.itertuples():
        color = "blue" if row.rank == 1 else "gray"
        badges.append(f":{color}-badge[{row.rank} · {MODEL_NAMES[row.algorithm]}]")
    st.markdown(" ".join(badges))

    best, fastest, tradeoff = automl.recommendations(rows)
    roles = {}
    for title, pick in (("Top recommendation", best), ("Fastest fit", fastest), ("Best trade-off", tradeoff)):
        roles.setdefault(pick.algorithm, []).append(title)
    picks = rows.set_index("algorithm")
    for column, (name, titles) in zip(st.columns(len(roles)), roles.items(), strict=True):
        pick = picks.loc[name]
        with column.container(border=True):
            st.caption(" · ".join(titles))
            st.markdown(f"**{MODEL_NAMES[name]}**")
            st.write(f"{pick.predicted_macro_f1:.1%} macro-F1 · {pick.estimated_fit_seconds:.3f} s")
    if best.algorithm != tradeoff.algorithm:
        saved = 100 * (1 - tradeoff.estimated_fit_seconds / best.estimated_fit_seconds)
        st.write(f"Compared with **{MODEL_NAMES[best.algorithm]}**, **{MODEL_NAMES[tradeoff.algorithm]}** "
                 f"is predicted to use **{relative_time(saved)}** training time.")
    ranked = rows.drop(columns="predicted_macro_f1")
    bars(ranked.assign(Model=ranked.algorithm.map(MODEL_NAMES)), "estimated_fit_seconds", "Model",
         "Estimated fit time (s) in recommendation order")
    show_times(ranked, "estimated_fit_seconds", reference, best.algorithm)
    st.caption("Fit time includes preprocessing. It excludes prediction and worker startup. "
               "Estimates reflect benchmark hardware and successful fits. Local times can vary.")
    unusual = automl.unusual_features(run["features"], table)
    if unusual:
        st.warning("Unlike the past datasets, so trust the ranking less: " + ", ".join(unusual))


def show_comparison(run, reference):
    st.subheader("Measured performance on your test data")
    result = automl.compare(run["outcomes"], run["ranking"])
    estimates = run["ranking"].set_index("algorithm")
    result.insert(4, "estimated_fit_seconds", result["algorithm"].map(estimates["estimated_fit_seconds"]))
    show_times(result, "fit_seconds", reference, run["ranking"].iloc[0]["algorithm"])
    for name, outcome in run["outcomes"].items():
        if outcome["status"] != "ok":
            st.warning(f"{name}: {outcome['status']} during {outcome['stage']}. {outcome['error'][:300]}")
    done = result.dropna(subset=["macro_f1"])
    if len(done):
        performance_charts(done, "macro_f1", "fit_seconds")
    return done["algorithm"].tolist()


def show_errors(run, names):
    st.subheader("Error analysis")
    name = st.selectbox("Model", names)
    outcome = run["outcomes"][name]
    rows = automl.answers(outcome)
    st.write(f"{rows['wrong'].sum()} of {len(rows)} test rows wrong")

    left, right = st.columns(2)
    counts = rows.groupby(["actual", "predicted"]).size().rename("rows").reset_index()
    # numbers do not fit once there are many classes, so those need the color legend.
    labelled = len(outcome["training_labels"]) <= 12
    base = alt.Chart(counts).encode(
        x=alt.X("predicted:N", title="Predicted", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", title="Actual"), tooltip=["actual", "predicted", "rows"])
    chart = base.mark_rect().encode(color=alt.Color(
        "rows:Q", title="Rows", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]),
        legend=None if labelled else alt.Legend()))
    if labelled:
        middle = (counts["rows"].min() + counts["rows"].max()) / 2
        chart += base.mark_text().encode(text="rows:Q", color=alt.condition(
            alt.datum.rows > middle, alt.value("white"), alt.value("#191919")))
    left.altair_chart(chart.properties(height=320), width="stretch")
    right.dataframe(automl.class_scores(outcome).sort_values("f1"), hide_index=True)

    column = st.selectbox("Error rate by column", list(run["X"].columns))
    rates = automl.error_rate(run["X"].loc[rows.index, column], rows["wrong"])
    bars(rates, "error_rate", "value", "Error rate")
    missed = rows[rows["wrong"]].drop(columns="wrong")
    # an upload can have its own column called actual or predicted.
    st.dataframe(missed.join(run["X"], suffixes=("", " (input)")))


def upload_page():
    st.title("Upload")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        source, key, default_target = file, file.file_id, None
    else:
        example = st.radio("Example dataset", list(EXAMPLES), horizontal=True)
        filename, default_target = EXAMPLES[example]
        source, key = ROOT / "examples" / filename, filename
    try:
        data = pd.read_csv(source) if file else read(source)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Could not read the CSV: {error}")
        return
    st.caption(f"{len(data):,} rows · {len(data.columns)} columns")
    st.dataframe(data.head(), hide_index=True)
    names = list(data.columns)

    # keys include the file so a new upload does not keep the old column choices.
    target = st.selectbox("Target to predict", names, key=f"target-{key}",
                          index=names.index(default_target) if default_target else len(names) - 1)
    reference = st.selectbox("Compare training time against", [None, *ALGORITHMS],
                             format_func=lambda name: name or "All five models in sequence")
    with st.expander("Advanced settings"):
        inputs = [name for name in names if name != target]
        group = st.selectbox("Keep rows together by ID", [None, *inputs],
                             key=f"group-{key}-{target}", help="Exclude the ID and hold out whole groups.")
        inputs = [n for n in inputs if n != group]
        text = [n for n in inputs if not pd.api.types.is_numeric_dtype(data[n])]
        unique = [n for n in text if data[n].nunique() > 0.5 * len(data)]
        ignored = st.multiselect("Ignore columns (IDs, names)", inputs, unique,
                                 key=f"ignored-{key}-{target}-{group}")
        kept = [name for name in inputs if name not in ignored]
        codes = st.multiselect("Treat as categorical (optional)", [n for n in kept if n not in text],
                               key=f"codes-{key}-{target}-{group}",
                               help="Choose numeric columns that represent labels, such as country codes.")

        method = st.radio("Validation method", ["Conservative", MEAN_THREE, RECHECK, MEAN_FIVE],
                          key=f"validation-{key}",
                          help="Conservative and three-repeat mean use 45 fits. Rechecking adds up to 25 "
                               "fits. The five-repeat mean adds 50 fits on up to 10,000 training rows.")
        use_history = False
        if method == RECHECK:
            st.caption("Use historical ranks only for data independent of all the listed sources. "
                       "For a related dataset or an unknown source, leave this off.")
            with st.popover("View reference datasets"):
                st.dataframe(read(ROOT / "data" / "screened_history.csv"), hide_index=True)
            use_history = st.checkbox("Use historical ranks for near ties (experimental)",
                                      key=f"history-{key}-{target}")

    categorical = [n for n in kept if n in text or n in codes]
    # changing any choice makes the old results wrong, so hide them.
    split_key = (key, target, group, ignored, categorical)
    choice = (split_key, method, use_history)
    table = recommendation_history()
    timeout = TIMEOUT
    if not file and example == "MiniBooNE":
        # Keep this benchmark family out of all three models for the demo.
        table = table.loc[table.dataset_group_id != "openml_41150"]
        timeout = 600
        st.caption("MiniBooNE is excluded from the recommendation history. Fitting all five models "
                   "can take several minutes.")
    with st.container(horizontal=True):
        compare = st.button("Rank and compare", type="primary")
        estimate = st.button("Estimate only")
    if compare or estimate:
        try:
            ids = None if group is None else data.loc[data[target].notna(), group].reset_index(drop=True)
            X, y, train, test, features = automl.prepare(data, target, categorical, ignored, ids=ids)
            wins, extra_fits, note = None, 0, ""
            ranking = automl.rank_algorithms(features, table)
            if compare:
                preview = st.empty()
                preview.caption(f"Initial estimate from history · {MODEL_NAMES[ranking.iloc[0].algorithm]}")
                training = X.iloc[train], y.iloc[train], categorical, None if ids is None else ids.iloc[train]
                try:
                    with st.spinner("Validating five classifiers on training rows…"):
                        # switching aggregation rules does not change the training folds.
                        previous, trials = st.session_state.get("validation_scores", (None, None))
                        if previous != split_key:
                            trials = validation.repeat_scores(*training, timeout=TIMEOUT)
                            st.session_state["validation_scores"] = split_key, trials
                        ranking, wins, extra_fits, note = validated_ranking(
                            *training, features, table, method, use_history, trials,
                        )
                except TimeoutError as error:
                    note = f"{error} Showing the estimate from history."
                finally:
                    preview.empty()
        except (ValueError, MemoryError) as error:
            st.error(str(error))
            return
        outcomes = {}
        run = {"choice": choice, "X": X, "features": features, "ranking": ranking,
               "outcomes": outcomes, "validated": wins is not None, "wins": wins,
               "extra_fits": extra_fits, "review": note}
        show_ranking(run, table, reference)
        if compare:
            with st.status("Training five models", expanded=True) as status:
                for name, outcome in automl.train_models(X, y, train, test, categorical, timeout):
                    outcomes[name] = outcome
                    st.write(f"{name}: {outcome['status']}")
                status.update(label="Finished", state="complete", expanded=False)
        st.session_state["run"] = run
    else:
        run = st.session_state.get("run")
        if not run or run["choice"] != choice:
            return
        show_ranking(run, table, reference)
    if not run["outcomes"]:
        return
    names = show_comparison(run, reference)
    if names:
        show_errors(run, names)


# ---------- research pages ----------

@st.cache_data
def predictions():
    return research.benchmark_predictions(recommendation_history())


@st.cache_data
def experiments(filename):
    return research.experiments(filename)


def highlights(*pairs):
    for column, (label, value) in zip(st.columns(len(pairs)), pairs, strict=True):
        column.metric(label, value, border=True)


def recommender_page():
    st.title("Recommenders")
    summary = experiments("summary")
    current = summary.loc[summary.method.eq(research.CURRENT)].iloc[0]
    st.write(f"Estimate only ranks classifiers with **{research.CURRENT}** and estimates macro-F1 "
             f"on recommendation cards with **{research.SCORER}**. The metrics below describe the ranker.")
    highlights(("Mean regret", f"{current.regret:.5f}"), ("Top-1", f"{current.top1:.1%}"),
               ("Top-3", f"{current.top3:.1%}"), ("NDCG", f"{current.ndcg:.4f}"))
    st.subheader("How the recommenders compare")
    st.caption("Five held-out folds · 160 complete tasks · 137 equally weighted dataset families. "
               "Teal marks the fast ranker. RF means random forest.")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    descriptions = {
        "regret": "Average macro-F1 lost by picking the recommended classifier instead of the best measured one.",
        "top1": "How often the first recommendation matched the best measured macro-F1, including ties.",
        "top3": "How often at least one of the first three recommendations matched the best measured macro-F1.",
        "ndcg": "Ranking quality from 0 to 1, with more weight on classifiers near the top.",
    }
    st.caption(descriptions[metric])
    ranked = summary.sort_values(metric, ascending=metric == "regret")
    fmt = {"regret": ".5f", "ndcg": ".4f"}.get(metric, ".1%")
    base = alt.Chart(ranked[["method", metric]]).encode(
        y=alt.Y("method:N", sort=None, title=None, axis=alt.Axis(labelLimit=280)),
        x=alt.X(metric, type="quantitative", title=None, axis=alt.Axis(format=fmt, tickCount=5)),
        tooltip=[alt.Tooltip("method:N", title="Recommender"),
                 alt.Tooltip(metric, type="quantitative", format=fmt, title=METRICS[metric])])
    marks = base.mark_bar(size=15, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum.method == research.CURRENT, alt.value("#0ea58c"), alt.value(BLUE)))
    labels = base.mark_text(align="left", dx=5, color="#888888").encode(
        text=alt.Text(metric, type="quantitative", format=fmt))
    st.altair_chart((marks + labels).properties(height=alt.Step(27), padding={"right": 60}), width="stretch")
    st.write(f"**{research.CURRENT}** reduced mean regret by **{current.saved_vs_most_frequent:.5f}** "
             f"compared with always choosing the most frequent winner "
             f"(95% paired interval {current.mf_ci_low:.5f} to {current.mf_ci_high:.5f}).")
    st.caption("These exploratory comparisons reuse the same families. Small differences can reflect sampling variation.")

    with st.expander("Grid search and training diagnostics"):
        tuning_panel()

    with st.expander("Does more training data help?"):
        family_learning_curves()


def family_learning_curves():
    labels = {key: METRICS[key] for key in ("regret", "top1", "top3")}
    labels["macro_recall"] = "Macro winner recall (higher is better)"
    metric = st.selectbox("Learning curve metric", list(labels), format_func=labels.get)
    data = read(research.RESULTS / "learning_curves/summary.csv").copy()
    spread = metric + "_sd"
    data["low"] = data[metric] - data[spread]
    data["high"] = data[metric] + data[spread]
    fmt = ".4f" if metric == "regret" else ".1%"
    base = alt.Chart(data).encode(
        x=alt.X("percent:Q", title="Available training families used (%)",
                axis=alt.Axis(values=[10, 20, 40, 60, 80, 100])),
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", columns=1)))
    band = base.mark_area(opacity=0.1).encode(
        y=alt.Y("low:Q", scale=alt.Scale(zero=False), title=labels[metric], axis=alt.Axis(format=fmt)),
        y2="high:Q")
    line = base.mark_line(point=True).encode(
        y=alt.Y(metric, type="quantitative", scale=alt.Scale(zero=False), title=labels[metric],
                axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("percent:Q", title="Training %"),
                 alt.Tooltip(metric, type="quantitative", title="Mean", format=fmt),
                 alt.Tooltip(spread, type="quantitative", title="Standard deviation", format=fmt)])
    st.altair_chart(band + line, width="stretch")
    st.caption("Each point uses the same 160 held-out tasks across five folds. Shading shows one standard "
               "deviation across 20 training samples. At 100% every sample uses all eligible training "
               "families, so the shading disappears. The ranker uses complete tasks only.")
    if metric == "macro_recall":
        st.caption("For each classifier, we measure how often it was picked when it won outright, "
                   "then average across the five classifiers.")


def tuning_panel():
    experiments = {"XGBRegressor + MI": "tuning", "XGBRanker + Fisher": "ranker_tuning",
                   "XGBRegressor + Fisher": "fisher_tuning"}
    model = st.selectbox("Tuning experiment", list(experiments))
    directory = research.RESULTS / experiments[model]
    ranking = model == "XGBRanker + Fisher"
    fisher = model == "XGBRegressor + Fisher"
    names = {"fixed": "Fixed settings", "rmse": "Tuned for RMSE", "regret": "Tuned for regret",
             "top1": "Tuned for top-1", "top3": "Tuned for top-3", "macro_recall": "Tuned for macro recall",
             "most_frequent": "Most frequent winner"}
    results = read(directory / "summary.csv").set_index("method").rename(index=names)
    if ranking:
        st.write("XGBRanker + Fisher tested 540 settings per outer fold. The fixed ranker achieved the "
                 "highest held-out top-1 and macro recall. Each classifier contributes equally to macro recall.")
    elif fisher:
        st.write("The fixed Fisher regressor had the highest top-3 coverage. Tuning for macro recall "
                 "recovered more unique KNN and logistic regression wins but increased mean regret.")
    else:
        st.write("XGBRegressor + MI tested 540 settings per outer fold. The current settings had the lowest "
                 "held-out regret. Tuning for prediction error slightly improved RMSE.")
    fields = ["regret", "top1", "top3", "macro_recall", "worst_regret"]
    if not ranking:
        fields.insert(0, "rmse")
    st.dataframe(results[fields].rename(
        columns={"rmse": "RMSE", "regret": "Mean regret", "top1": "Top-1", "top3": "Top-3",
                 "macro_recall": "Macro recall", "worst_regret": "Worst regret"}).rename_axis("Selection"),
        column_config={name: st.column_config.NumberColumn(format="percent")
                       for name in ("Top-1", "Top-3", "Macro recall")})
    views = ["Learning curves", "Grid scores", "Winner recall"]
    if fisher:
        views.append("Shortlists")
    view = st.radio("Explore", views, horizontal=True)
    if view == "Learning curves":
        data = read(directory / "curves.csv")
        left, right = st.columns(2)
        measures = ["Top-1", "Regret"] if ranking else ["RMSE", "MAE", "Regret", "Top-1"]
        if fisher:
            measures.append("Top-3")
        metric = left.selectbox("Measure", measures)
        fold = right.selectbox("Outer fold", ["Mean of folds", 1, 2, 3, 4, 5])
        if fold == "Mean of folds":
            data = data.groupby("round", as_index=False).mean()
        else:
            data = data.loc[data.fold == fold]
        key = metric.lower().replace("-", "")
        if ranking or metric in ("RMSE", "MAE"):
            data = data.rename(columns={f"train_{key}": "Training", f"heldout_{key}": "Held-out"})
            series = ["Training", "Held-out"]
        else:
            data = data.rename(columns={key: "Held-out"})
            series = ["Held-out"]
        points = data.melt(id_vars="round", value_vars=series, var_name="Data", value_name="score")
        line = alt.Chart(points).mark_line().encode(
            x=alt.X("round:Q", title="Boosting round"), color=alt.Color("Data:N", title=None),
            y=alt.Y("score:Q", title=metric, scale=alt.Scale(zero=False)),
            tooltip=["Data:N", "round:Q", alt.Tooltip("score:Q", title=metric, format=".5f")])
        marker = alt.Chart(pd.DataFrame({"round": [100]})).mark_rule(color=GRAY, strokeDash=[5, 4]).encode(x="round:Q")
        st.altair_chart((line + marker).properties(height=300), width="stretch")
        st.caption("Fixed settings extended to 500 rounds. The dashed line marks 100 trees. "
                   "The fold mean weights each fold equally. These curves did not guide tuning.")
    elif view == "Grid scores":
        grid = read(directory / "inner_scores.csv")
        options = [name for name in ("top3", "top1", "regret", "macro_recall", "rmse") if name in grid]
        labels = {"top3": "Top-3", "top1": "Top-1", "regret": "Regret", "macro_recall": "Macro recall", "rmse": "RMSE"}
        metric = st.selectbox("Inner validation metric", options, format_func=labels.get)
        minimize = metric in ("regret", "rmse")
        for field, title in (("max_depth", "Tree depth"), ("min_child_weight", "Minimum child weight")):
            cells = grid.groupby([field, "learning_rate" if field == "max_depth" else "reg_lambda"],
                                 as_index=False)[metric].mean()
            row = cells.columns[1]
            base = alt.Chart(cells).encode(
                x=alt.X(field, type="ordinal", title=title),
                y=alt.Y(row, type="ordinal", title="Learning rate" if row == "learning_rate" else "L2 penalty"),
                tooltip=[field, row, metric])
            heat = base.mark_rect().encode(color=alt.Color(metric, type="quantitative", title=None,
                                                          scale=alt.Scale(scheme="blues", reverse=minimize)))
            middle = (cells[metric].min() + cells[metric].max()) / 2
            dark = alt.datum[metric] < middle if minimize else alt.datum[metric] > middle
            labels = base.mark_text().encode(text=alt.Text(metric, type="quantitative", format=".4f"),
                color=alt.condition(dark,
                                    alt.value("white"), alt.value("#15283c")))
            st.altair_chart((heat + labels).properties(height=145), width="stretch")
        st.caption("Darker cells show better inner validation results averaged over other settings and outer folds.")
        st.dataframe(read(directory / "selected.csv").replace({"method": names}), hide_index=True)
    elif view == "Shortlists":
        costs = read(directory / "shortlist_summary.csv").set_index("method").rename(index=names)
        st.caption("A hit means at least one of the three recommended classifiers won. "
                   "Coverage weights families equally. Fit savings compare the three models with all five.")
        st.dataframe(costs[["hits", "top3", "family_mean_saved", "total_fraction_saved"]].rename(
            columns={"hits": "Hits out of 160", "top3": "Top-3", "family_mean_saved": "Mean savings by family",
                     "total_fraction_saved": "Total time saved"}).rename_axis("Selection"),
            column_config={key: st.column_config.NumberColumn(format="percent")
                           for key in ("Top-3", "Mean savings by family", "Total time saved")})
        st.caption("Savings use recorded sequential fit times. They exclude prediction, recommendation "
                   "and any extra validation needed to choose among the three.")
        counts = read(directory / "shortlist_recall.csv").replace({"method": names, "algorithm": MODEL_NAMES})
        counts["coverage"] = counts.recovered / counts.unique_wins
        st.dataframe(counts, hide_index=True, column_config={
            "coverage": st.column_config.NumberColumn("Top-3 recall", format="percent"),
            "algorithm": "Classifier", "method": "Selection", "unique_wins": "Unique wins",
            "included": "Shortlisted", "recovered": "Wins covered"})
    else:
        recall = read(directory / "winner_recall.csv").replace({"method": names, "algorithm": MODEL_NAMES})
        st.altair_chart(alt.Chart(recall).mark_bar().encode(
            y=alt.Y("algorithm:N", title=None), yOffset="method:N",
            x=alt.X("recall:Q", axis=alt.Axis(format=".0%"), title="Share of unique wins recovered"),
            color=alt.Color("method:N", title=None),
            tooltip=["algorithm", "method", "unique_wins", "recovered", "recommended"]
        ).properties(height=320), width="stretch")
        st.caption("Recall counts only tasks with one outright winner. Recommendations include all complete tasks.")
        st.dataframe(recall, hide_index=True, column_config={
            "recall": st.column_config.NumberColumn("Recall", format="percent"),
            "algorithm": "Classifier", "method": "Selection", "unique_wins": "Unique wins",
            "recommended": "Recommendations", "recovered": "Wins recovered"})


def filtered(table):
    """Apply one row of size filters to the benchmark table."""
    left, middle, right = st.columns(3)
    size = left.selectbox("Training rows", ["All", "Under 1,000", "1,000 to 10,000", "Over 10,000"])
    classes = middle.selectbox("Classes", ["All", "Two", "Three or more"])
    gaps = right.selectbox("Missing values", ["All", "None", "Some"])
    low, high = {"All": (0, np.inf), "Under 1,000": (0, 999), "1,000 to 10,000": (1000, 10000),
                 "Over 10,000": (10001, np.inf)}[size]
    keep = table["n_samples"].between(low, high)
    if classes != "All":
        keep &= table["n_classes"].eq(2) == (classes == "Two")
    if gaps != "All":
        keep &= table["missing_ratio"].eq(0) == (gaps == "None")
    return table[keep]


def dataset_page():
    st.title("Datasets")
    table = filtered(predictions())
    if table.empty:
        st.info("No datasets match these filters.")
        return
    tasks = table.drop_duplicates("task_id").set_index("task_id")
    task = st.selectbox("Dataset", list(tasks.index),
                        format_func=lambda i: f"{tasks.loc[i, 'dataset_name']} (task {i})")
    rows = table.loc[table.task_id == task].sort_values("rank")
    first = rows.iloc[0]
    done = rows.loc[rows.status == "ok"]
    st.caption(f"{int(first.n_samples):,} training rows · {int(first.n_features):,} features · "
               f"{int(first.n_classes)} classes · held-out fold {first.fold}. "
               "The prediction models trained on other dataset families.")
    highlights(("Held-out recommendation", MODEL_NAMES[first.algorithm]),
               ("Predicted macro-F1", f"{first.predicted_macro_f1:.1%}"),
               ("Measured macro-F1", f"{first.macro_f1:.1%}" if pd.notna(first.macro_f1) else "Unavailable"))
    if len(done):
        performance_charts(done, "macro_f1", "fit_seconds")
    display = rows[["rank", "algorithm", "macro_f1", "predicted_seconds", "fit_seconds", "status"]].copy()
    display["algorithm"] = display.algorithm.map(MODEL_NAMES)
    st.dataframe(display, hide_index=True, column_config={
        "algorithm": "Classifier",
        "macro_f1": st.column_config.NumberColumn("Measured macro-F1", format="percent"),
        "predicted_seconds": st.column_config.NumberColumn("Estimated fit (s)", format="%.3f"),
        "fit_seconds": st.column_config.NumberColumn("Measured fit (s)", format="%.3f"), "status": "Status"})
    per_split = experiments("per_split")
    picks = per_split.loc[per_split.task_id == task]
    if picks.empty:
        st.info("This task has incomplete results. Time estimates cover successful fits only. "
                "A five-way regret comparison is unavailable.")
        st.dataframe(rows.loc[rows.status != "ok", ["algorithm", "status", "stage"]], hide_index=True)
    else:
        with st.expander("Compare recommendations for this task"):
            st.caption("Methods with published per-task results, sorted by measured regret.")
            show_picks(picks.sort_values("regret"), ["method"])
    st.subheader("Largest recommendation errors")
    st.caption(f"The ten largest macro-F1 gaps for {research.CURRENT} among matching complete tasks.")
    misses = per_split.loc[per_split.method.eq(research.CURRENT) & per_split.task_id.isin(tasks.index)]
    if misses.empty:
        st.info("No complete tasks match the filters.")
    else:
        misses = misses.nlargest(10, "regret").join(tasks["dataset_name"], on="task_id")
        show_picks(misses, ["dataset_name", "task_id"])


def show_picks(rows, keys):
    picks = rows[keys + ["recommendation", "selected_macro_f1", "best_macro_f1", "regret"]].copy()
    picks["recommendation"] = picks.recommendation.map(MODEL_NAMES)
    st.dataframe(picks, hide_index=True, column_config={
        "method": "Recommender", "dataset_name": "Dataset", "task_id": "Task",
        "recommendation": "Classifier", "regret": st.column_config.NumberColumn("Regret", format="%.5f"),
        "selected_macro_f1": st.column_config.NumberColumn("Selected macro-F1", format="percent"),
        "best_macro_f1": st.column_config.NumberColumn("Best macro-F1", format="percent")})


def algorithm_page():
    st.title("Algorithms")
    table = filtered(predictions())
    failed = table.loc[table.status != "ok"]
    complete = table.loc[table.groupby(SPLIT).macro_f1.transform("count").eq(len(ALGORITHMS))]
    highlights(("Complete tasks", f"{complete.task_id.nunique():,}"),
               ("Successful fits", f"{len(table) - len(failed):,}"), ("Failed runs", f"{len(failed):,}"))
    if complete.empty:
        st.info("No complete datasets match these filters.")
    else:
        summary = research.algorithm_summary(complete)
        st.subheader("Performance and training cost")
        st.caption("Mean macro-F1 and median fit time across complete tasks. Each task counts equally.")
        performance_charts(summary, "macro_f1", "fit_seconds", aggregate=True)
        st.subheader("Winners and recommendations")
        st.caption(f"Wins include ties. Fast picks show the first choice of {research.CURRENT} "
                   "when the dataset family was held out.")
        summary["Classifier"] = summary.algorithm.map(MODEL_NAMES)
        left, right = st.columns(2)
        with left:
            bars(summary, "wins", "Classifier", "Tasks won")
        with right:
            bars(summary, "picks", "Classifier", "Fast picks")
        with st.expander("Explore individual fits and score distributions"):
            name = st.selectbox("Highlight", list(ALGORITHMS), index=4, format_func=MODEL_NAMES.get)
            chart_data = complete.assign(algorithm=complete.algorithm.map(MODEL_NAMES))
            selected = alt.datum.algorithm == MODEL_NAMES[name]
            st.altair_chart(time_chart(chart_data, "dataset_name").mark_circle(size=60).encode(
                color=alt.condition(selected, alt.value(BLUE), alt.value(GRAY)),
                opacity=alt.condition(selected, alt.value(0.9), alt.value(0.2))), width="stretch")
            st.altair_chart(alt.Chart(chart_data).mark_boxplot(color=BLUE, size=18).encode(
                x=alt.X("macro_f1:Q", title="Macro-F1", axis=alt.Axis(format=".0%")),
                y=alt.Y("algorithm:N", title=None)).properties(height=alt.Step(32)), width="stretch")
    if len(failed):
        with st.expander(f"Failed runs ({len(failed)})"):
            st.dataframe(failed[["dataset_name", "algorithm", "status", "stage", "elapsed_seconds"]],
                         hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="MetaSelect", layout="wide")
    st.navigation([
        st.Page(upload_page, title="Upload", default=True),
        st.Page(recommender_page, title="Recommenders"),
        st.Page(dataset_page, title="Datasets"),
        st.Page(algorithm_page, title="Algorithms"),
    ]).run()
