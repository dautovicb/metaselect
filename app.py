"""MetaSelect dashboard. Run with: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import automl
from src.benchmark import ALGORITHMS, ROOT
from src.meta_dataset import DATA_DIR, SPLIT
from src.meta_evaluation.training_time import time_savings
from src.supervised_features import MI_COLUMNS

REPORTS = ROOT / "results/baseline"
EXAMPLE = ROOT / "examples/titanic.csv"
TIMEOUT = 60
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
    table = read(DATA_DIR / "meta_dataset.csv")
    information = read(DATA_DIR / "supervised_features.csv")
    return table.merge(information[SPLIT + MI_COLUMNS], on=SPLIT, how="left", validate="many_to_one")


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
        y=alt.Y("macro_f1:Q", scale=alt.Scale(zero=False, padding=20), title="Macro-F1"),
        tooltip=[detail, "algorithm", alt.Tooltip("macro_f1:Q", format=".4f"),
                 alt.Tooltip("fit_seconds:Q", format=".3f")],
    )
    return base


# ---------- upload page ----------

def show_times(rows, column, reference, recommended):
    estimated = column == "estimated_fit_seconds"
    label = "Estimated" if estimated else "Measured"
    baseline, savings = time_savings(rows.set_index("algorithm")[column], reference)
    against = MODEL_NAMES.get(reference, "all five models in sequence")
    if pd.isna(baseline):
        st.caption(f"{label} comparison unavailable because fit time is missing for the reference.")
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
    display = rows.copy()
    for key in ("predicted_macro_f1", "macro_f1", "accuracy"):
        if key in display:
            display[key] = display[key] * 100
    display["Training time vs reference"] = display["algorithm"].map(savings).map(relative_time)
    st.dataframe(display, hide_index=True, column_config={
        "predicted_macro_f1": st.column_config.NumberColumn("Predicted macro-F1", format="%.1f%%"),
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


def performance_charts(rows, score, seconds):
    """Keep the same classifier order across both axes, even for tied values."""
    data = rows.copy()
    data["Model"] = data.algorithm.map(MODEL_NAMES)
    score_title = "Predicted macro-F1" if score == "predicted_macro_f1" else "Measured macro-F1"
    time_title = "Estimated fit time" if seconds == "estimated_fit_seconds" else "Measured fit time"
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


def show_ranking(run, table, reference):
    st.subheader("MetaSelect’s recommended ranking")
    rows = run["ranking"]
    best, fastest, tradeoff = automl.recommendations(rows)
    roles = {}
    for title, pick in (("Best performance", best), ("Fastest fit", fastest), ("Best trade-off", tradeoff)):
        roles.setdefault(pick.algorithm, []).append(title)
    picks = rows.set_index("algorithm")
    for column, (name, titles) in zip(st.columns(len(roles)), roles.items(), strict=True):
        pick = picks.loc[name]
        with column.container(border=True):
            st.caption(" · ".join(titles))
            st.markdown(f"**{MODEL_NAMES[name]}**")
            st.write(f"{pick.predicted_macro_f1:.1%} macro-F1 · {pick.estimated_fit_seconds:.3f} s")
    st.caption("Best trade-off is the fastest fit within 2 percentage points of the highest predicted macro-F1.")
    if best.algorithm != tradeoff.algorithm:
        saved = 100 * (1 - tradeoff.estimated_fit_seconds / best.estimated_fit_seconds)
        gap = 100 * (best.predicted_macro_f1 - tradeoff.predicted_macro_f1)
        st.write(f"Compared with **{MODEL_NAMES[best.algorithm]}**, **{MODEL_NAMES[tradeoff.algorithm]}** is predicted to use "
                 f"**{relative_time(saved)}** training time with a macro-F1 gap of **{gap:.2f} percentage points**.")
    performance_charts(rows, "predicted_macro_f1", "estimated_fit_seconds")
    st.caption("Macro-F1 gives each class equal weight. Percentages estimate performance, "
               "and measured scores can differ.")
    show_times(rows, "estimated_fit_seconds", reference, best.algorithm)
    st.caption("Fit time includes preprocessing. It excludes prediction and worker startup. "
               "Estimates reflect benchmark hardware and successful fits. Local times can vary.")
    unusual = automl.unusual_features(run["features"], table)
    if unusual:
        st.warning("Unlike the past datasets, so trust the ranking less: " + ", ".join(unusual))


def show_comparison(run, reference):
    st.subheader("Measured performance on your test data")
    result = automl.compare(run["outcomes"], run["ranking"])
    estimates = run["ranking"].set_index("algorithm")
    result.insert(2, "predicted_macro_f1", result["algorithm"].map(estimates["predicted_macro_f1"]))
    result.insert(5, "estimated_fit_seconds", result["algorithm"].map(estimates["estimated_fit_seconds"]))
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
    if not file:
        st.caption("Example: Titanic")
    try:
        data = pd.read_csv(file or EXAMPLE)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Could not read the CSV: {error}")
        return
    st.dataframe(data.head(), hide_index=True)
    names = list(data.columns)

    # keys include the file so a new upload does not keep the old column choices.
    key = file.file_id if file else "example"
    target = st.selectbox("Target to predict", names, key=f"target-{key}",
                          index=len(names) - 1 if file else names.index("survived"))
    inputs = [name for name in names if name != target]
    text = [n for n in inputs if not pd.api.types.is_numeric_dtype(data[n])]
    # a name or ticket column gives almost every row its own category.
    unique = [n for n in text if data[n].nunique() > 0.5 * len(data)]
    with st.expander("Advanced settings"):
        ignored = st.multiselect("Ignore columns (IDs, names)", inputs, unique,
                                 key=f"ignored-{key}-{target}")
        kept = [name for name in inputs if name not in ignored]
        codes = st.multiselect("Treat as categorical (optional)", [n for n in kept if n not in text],
                               key=f"codes-{key}-{target}",
                               help="Choose numeric columns that represent labels, such as country codes.")

    categorical = [n for n in kept if n in text or n in codes]
    # changing any choice makes the old results wrong, so hide them.
    choice = (key, target, ignored, categorical)
    table = recommendation_history()
    reference = st.selectbox("Compare training time against", [None, *ALGORITHMS],
                             format_func=lambda name: name or "All five models in sequence")
    with st.container(horizontal=True):
        compare = st.button("Rank and compare", type="primary")
        estimate = st.button("Estimate only")
    if compare or estimate:
        try:
            X, y, train, test, features = automl.prepare(data, target, categorical, ignored)
        except (ValueError, MemoryError) as error:
            st.error(str(error))
            return
        ranking = automl.rank_algorithms(features, table)
        outcomes = {}
        run = dict(choice=choice, X=X, features=features, ranking=ranking, outcomes=outcomes)
        show_ranking(run, table, reference)
        if compare:
            with st.status("Training five models", expanded=True) as status:
                for name, outcome in automl.train_models(X, y, train, test, categorical, TIMEOUT):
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
def gain(per_split, method, baseline):
    """Bootstrap the regret saved over a baseline, one dataset family per draw."""
    regret = per_split.pivot(index=["dataset_group_id", "task_id"], columns="method", values="regret")
    saved = (regret[baseline] - regret[method]).groupby("dataset_group_id").mean().to_numpy()
    draws = np.random.default_rng(42).choice(saved, (5000, len(saved))).mean(axis=1)
    return saved.mean(), *np.percentile(draws, [2.5, 97.5])


def recommender_page():
    st.title("Recommenders")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    summary = read(REPORTS / "summary.csv")
    summary = summary[summary["weighting"] == "group_macro"].sort_values(metric, ascending=metric == "regret")
    bars(summary, metric, "method", METRICS[metric])
    mean, low, high = gain(read(REPORTS / "per_split.csv"), "xgb_ranker", "most_frequent")
    st.write(f"Regret saved by xgb_ranker over most_frequent: {mean:+.4f} "
             f"(95% interval {low:+.4f} to {high:+.4f})")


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
    table = filtered(read(DATA_DIR / "meta_dataset.csv"))
    if table.empty:
        st.info("No datasets match these filters.")
        return
    tasks = table.drop_duplicates("task_id").set_index("task_id")
    task = st.selectbox("Dataset", list(tasks.index),
                        format_func=lambda i: f"{tasks.loc[i, 'dataset_name']} (task {i})")
    per_split = read(REPORTS / "per_split.csv")
    left, right = st.columns(2)
    with left:
        rows = table[table["task_id"] == task].sort_values("macro_f1", ascending=False)
        if rows["macro_f1"].notna().any():
            bars(rows.dropna(subset=["macro_f1"]), "macro_f1", "algorithm", "Macro-F1")
        failed = rows[rows["status"] != "ok"]
        if len(failed):
            st.dataframe(failed[["algorithm", "status", "stage"]], hide_index=True)
    with right:
        picks = per_split[per_split["task_id"] == task]
        if picks.empty:
            st.info("Not evaluated, because at least one of the five models has no score.")
        else:
            st.dataframe(picks[["method", "recommendation", "selected_macro_f1", "regret"]], hide_index=True)
    st.subheader("Biggest xgb_ranker misses")
    misses = per_split[(per_split["method"] == "xgb_ranker") & per_split["task_id"].isin(tasks.index)]
    misses = misses.nlargest(10, "regret").join(tasks["dataset_name"], on="task_id")
    st.dataframe(misses[["dataset_name", "recommendation", "selected_macro_f1", "best_macro_f1", "regret"]],
                 hide_index=True)


def algorithm_page():
    st.title("Algorithms")
    table = filtered(read(DATA_DIR / "meta_dataset.csv"))
    scores = table.pivot(index="task_id", columns="algorithm", values="macro_f1").dropna()
    if scores.empty:
        st.info("No complete datasets match these filters.")
        return
    complete = table[table["task_id"].isin(scores.index)]
    left, right = st.columns(2)
    with left:
        wins = scores.eq(scores.max(axis=1), axis=0).sum().rename("wins").reset_index()
        bars(wins.sort_values("wins", ascending=False), "wins", "algorithm", "Datasets won")
    with right:
        st.altair_chart(alt.Chart(complete).mark_boxplot(color=BLUE, size=18).encode(
            x=alt.X("macro_f1:Q", title="Macro-F1"), y=alt.Y("algorithm:N", title=None),
        ).properties(height=alt.Step(32)), width="stretch")

    name = st.selectbox("Highlight", list(ALGORITHMS), index=4)
    color = alt.condition(alt.datum.algorithm == name, alt.value(BLUE), alt.value(GRAY))
    opacity = alt.condition(alt.datum.algorithm == name, alt.value(0.9), alt.value(0.2))
    st.altair_chart(time_chart(complete, "dataset_name").mark_circle(size=60)
                    .encode(color=color, opacity=opacity), width="stretch")
    st.subheader("Failed runs")
    failed = table[table["status"] != "ok"]
    st.dataframe(failed[["dataset_name", "algorithm", "status", "stage", "elapsed_seconds"]], hide_index=True)


st.set_page_config(page_title="MetaSelect", layout="wide")
st.navigation([
    st.Page(upload_page, title="Upload", default=True),
    st.Page(recommender_page, title="Recommenders"),
    st.Page(dataset_page, title="Datasets"),
    st.Page(algorithm_page, title="Algorithms"),
]).run()
