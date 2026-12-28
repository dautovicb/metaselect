"""Measure held-out permutation importance and retrain without each feature or group."""
import numpy as np
import pandas as pd

from ..benchmark import ALGORITHMS, ROOT
from ..meta_dataset import DATA_DIR, SPLIT, load_published_table
from ..meta_features import FEATURE_COLUMNS
from ..supervised_features import FISHER_COLUMNS, MI_COLUMNS
from .metrics import summarize
from .ranking import evaluate_ranking
from .regression import evaluate_regression
from .supervised import paired_gain

GROUPS = {
    "dimensions": ["n_samples", "n_features", "dimensionality_ratio"],
    "missingness": ["missing_ratio", "features_with_missing_ratio", "max_feature_missing_ratio"],
    "class_distribution": ["n_classes", "majority_class_ratio", "minority_class_ratio",
                           "imbalance_ratio", "class_entropy"],
    "predictor_statistics": ["numeric_ratio", "mean_absolute_skewness", "mean_absolute_correlation"],
    "information": MI_COLUMNS,
    "fisher": FISHER_COLUMNS,
}
MODELS = {
    "ranker": (evaluate_ranking, FEATURE_COLUMNS),
    "ranker_fisher": (evaluate_ranking, FEATURE_COLUMNS + FISHER_COLUMNS),
    "regressor_information": (evaluate_regression, FEATURE_COLUMNS + MI_COLUMNS),
}
REPEATS = 30


def shuffled_inputs(blocks, columns, orders):
    """Move descriptors together between tasks, keeping candidate identities fixed."""
    copies = np.repeat(blocks[None], len(orders), axis=0)
    copies[..., columns] = blocks[orders][..., columns]
    return copies.reshape(-1, blocks.shape[-1])


def permutation_regret(model, inputs, rows, features, removals):
    """Score permutations within one held-out fold, using only complete tasks."""
    width = len(ALGORITHMS)
    complete = rows.groupby(SPLIT).macro_f1.transform("count").eq(width)
    rows = rows.loc[complete]
    blocks = inputs[complete.to_numpy()].reshape(-1, width, inputs.shape[1])
    observed = rows.macro_f1.to_numpy().reshape(-1, width)
    rng = np.random.default_rng(42 + int(rows.fold.iloc[0]))
    orders = np.array([rng.permutation(len(blocks)) for _ in range(REPEATS)])
    result = rows.iloc[::width][["dataset_group_id", *SPLIT]].copy()
    for name, removed in removals.items():
        columns = [features.index(f) for f in removed]
        shuffled = shuffled_inputs(blocks, columns, orders)
        predictions = model.predict(shuffled).reshape(REPEATS, len(blocks), width)
        # argmax selects the first candidate on ties, as in the main evaluation.
        choices = predictions.argmax(axis=2)
        selected = observed[np.arange(len(blocks)), choices]
        result[name] = observed.max(axis=1) - selected.mean(axis=0)
    return result


def experiment(plan, table, evaluate, features):
    removals = {f: [f] for f in features}
    removals.update({k: v for k, v in GROUPS.items() if set(v) <= set(features)})
    folds = []

    def inspect(model, inputs, rows):
        folds.append(permutation_regret(model, inputs, rows, features, removals))

    _, reference = evaluate(plan, table, feature_columns=features, on_fold=inspect)
    original = reference.groupby("dataset_group_id").regret.mean()
    shuffled = pd.concat(folds).groupby("dataset_group_id")[list(removals)].mean()
    metrics = ["regret", "top1", "top3", "ndcg"]
    yield dict(removed="none", kind="reference", **summarize(reference).loc["group_macro", metrics])

    for name, removed in removals.items():
        remaining = [f for f in features if f not in removed]
        _, reduced = evaluate(plan, table, feature_columns=remaining)
        regret = reduced.groupby("dataset_group_id").regret.mean()
        # Positive differences mean worse recommendations after perturbation.
        delta, low, high = paired_gain(regret, original)
        importance, _, _ = paired_gain(shuffled[name], original)
        yield dict(removed=name, kind="group" if name in GROUPS else "feature",
                   permutation_delta=importance, ablation_delta=delta, ci_low=low, ci_high=high,
                   **summarize(reduced).loc["group_macro", metrics])


def main():
    plan = pd.read_csv(ROOT / "results/baseline/folds.csv")
    table = load_published_table(DATA_DIR).drop(columns="batch_id")
    features = pd.read_csv(DATA_DIR / "supervised_features.csv")
    if not features[SPLIT].sort_values(SPLIT, ignore_index=True).equals(plan[SPLIT]):
        raise ValueError("Expected one feature row per split")
    table = table.merge(features, on=SPLIT, validate="many_to_one")
    records = []
    for name, (evaluate, columns) in MODELS.items():
        print("Evaluating", name, flush=True)
        for row in experiment(plan, table, evaluate, columns):
            records.append(dict(model=name, **row))
    output = ROOT / "results/ablation"
    output.mkdir(exist_ok=True)
    summary = pd.DataFrame(records)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
