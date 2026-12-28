"""MetaSelect dashboard. Run with: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import automl
from src.benchmark import ALGORITHMS, ROOT
from src.expanded_dataset import EXPANDED

REPORTS = ROOT / "reports/meta-evaluation"
EXAMPLE = ROOT / "examples/titanic.csv"
TIMEOUT = 60
BLUE, GRAY = "#338ced", "#9c9c9c"
METRICS = {"regret": "Mean regret (lower is better)", "top1": "Top-1 (higher is better)",
           "top3": "Top-3 (higher is better)", "ndcg": "NDCG (higher is better)"}


@st.cache_data
def read(path):
    return pd.read_csv(path)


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

def show_ranking(run, table):
    st.subheader("MetaSelect’s recommended ranking")
    st.caption("Based on past datasets, our recommender predicts which algorithms will perform best on yours.")
    st.dataframe(run["ranking"][["rank", "algorithm"]], hide_index=True, width="content")
    unusual = automl.unusual_features(run["features"], table)
    if unusual:
        st.warning("Unlike the past datasets, so trust the ranking less: " + ", ".join(unusual))


def show_comparison(run):
    st.subheader("Measured performance on your test data")
    result = automl.compare(run["outcomes"], run["ranking"])
    st.dataframe(result, hide_index=True)
    for name, outcome in run["outcomes"].items():
        if outcome["status"] != "ok":
            st.warning(f"{name}: {outcome['status']} during {outcome['stage']}. {outcome['error'][:300]}")
    done = result.dropna(subset=["macro_f1"])
    if len(done):
        left, right = st.columns(2)
        with left:
            bars(done, "macro_f1", "algorithm", "Macro-F1")
        base = time_chart(done, "predicted_rank")
        right.altair_chart(base.mark_circle(size=110, color=BLUE)
                           + base.mark_text(dy=-13, color="#808080").encode(text="algorithm"), width="stretch")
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
    table = read(EXPANDED / "meta_dataset.csv")
    if st.button("Rank and compare", type="primary"):
        try:
            X, y, train, test, features = automl.prepare(data, target, categorical, ignored)
        except (ValueError, MemoryError) as error:
            st.error(str(error))
            return
        ranking = automl.rank_algorithms(features, table)
        outcomes = {}
        run = dict(choice=choice, X=X, features=features, ranking=ranking, outcomes=outcomes)
        show_ranking(run, table)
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
        show_ranking(run, table)
    names = show_comparison(run)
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
    left, right = st.columns(2)
    scope = left.selectbox("Collection", ["expanded", "full", "pilot"],
                           format_func={"expanded": "CC18 + TabZilla", "full": "CC18", "pilot": "Pilot"}.get)
    metric = right.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    summary = read(REPORTS / scope / "summary.csv")
    summary = summary[summary["weighting"] == "group_macro"].sort_values(metric, ascending=metric == "regret")
    bars(summary, metric, "method", METRICS[metric])
    mean, low, high = gain(read(REPORTS / scope / "per_split.csv"), "xgb_ranker", "most_frequent")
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
    table = filtered(read(EXPANDED / "meta_dataset.csv"))
    if table.empty:
        st.info("No datasets match these filters.")
        return
    tasks = table.drop_duplicates("task_id").set_index("task_id")
    task = st.selectbox("Dataset", list(tasks.index),
                        format_func=lambda i: f"{tasks.loc[i, 'dataset_name']} (task {i})")
    per_split = read(REPORTS / "expanded/per_split.csv")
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
    table = filtered(read(EXPANDED / "meta_dataset.csv"))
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
