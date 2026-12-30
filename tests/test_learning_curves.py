import numpy as np
import pandas as pd

from src.meta_evaluation.learning_curves import GROUP, METRICS, OUTPUT, SIZES, benchmark, subsets


def test_training_samples_are_nested_and_hold_out_whole_families():
    rows = benchmark()
    order = np.random.default_rng(7).permutation(rows[GROUP].unique())
    for fold in rows.fold.unique():
        test = rows.loc[rows.fold == fold]
        available = set(rows[GROUP]) - set(test[GROUP])
        previous = set()
        for size, subset in subsets(rows, fold, order):
            pd.testing.assert_frame_equal(subset.loc[subset.fold == fold], test)
            train = set(subset.loc[subset.fold != fold, GROUP])
            assert previous < train <= available
            assert len(train) == round(size * len(available) / 100)
            assert subset.equals(rows.loc[rows[GROUP].isin(train | set(test[GROUP]))])
            previous = train


def test_published_curves_match_fixed_models_and_runs():
    runs = pd.read_csv(OUTPUT / "runs.csv")
    summary = pd.read_csv(OUTPUT / "summary.csv").set_index(["model", "percent"])
    grouped = runs.groupby(["model", "percent"])[METRICS]
    np.testing.assert_allclose(summary[METRICS], grouped.mean())
    np.testing.assert_allclose(summary[[m + "_sd" for m in METRICS]], grouped.std(), atol=1e-12)
    for model, folder in [("XGBRegressor + MI", "tuning"), ("XGBRegressor + Fisher", "fisher_tuning"),
                          ("XGBRanker + Fisher", "ranker_tuning")]:
        table = runs.loc[runs.model == model]
        assert set(table.seed) == set(range(20))
        assert all(tuple(group.percent) == SIZES for _, group in table.groupby("seed"))
        fixed = pd.read_csv(OUTPUT.parent / folder / "summary.csv").set_index("method").loc["fixed"]
        for metric in METRICS:
            np.testing.assert_allclose(table.loc[table.percent == 100, metric], fixed[metric])
