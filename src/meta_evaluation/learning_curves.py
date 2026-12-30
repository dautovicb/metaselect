"""Vary training family count while keeping published test folds and model settings fixed."""

import numpy as np
import pandas as pd

from .folds import GROUP
from .tuning import FIXED, ROOT, benchmark, fit_model, matrices, performance, targets, top_three

OUTPUT = ROOT / "results/learning_curves"
SIZES = (10, 20, 40, 60, 80, 100)
METRICS = ["regret", "top1", "top3", "macro_recall"]
MODELS = {
    "XGBRegressor + MI": {},
    "XGBRegressor + Fisher": {"fisher": True},
    "XGBRanker + Fisher": {"ranking": True},
}


def subsets(rows, fold, order):
    """Keep the relative order of shared families when the ranker excludes partial tasks."""
    test = rows.fold.eq(fold)
    eligible = set(rows.loc[~test, GROUP])
    families = [family for family in order if family in eligible]
    for size in SIZES:
        count = max(1, round(len(families) * size / 100))
        yield size, rows.loc[test | rows[GROUP].isin(families[:count])]


def evaluate(rows, order, **options):
    target = targets(rows)
    predictions = {size: np.empty(len(rows)) for size in SIZES}
    for fold in sorted(rows.fold.unique()):
        for size, subset in subsets(rows, fold, order):
            x, y, validation = matrices(subset, fold, **options)
            model = fit_model(x, y, FIXED, ranking=options.get("ranking", False))
            predictions[size][rows.fold.eq(fold)] = model.predict(validation)
    for size, estimates in predictions.items():
        # Compute recall on pooled held-out tasks so every classifier has unique wins.
        recall, regret, top1 = performance(target, estimates, ranking=True)
        yield dict(percent=size, regret=regret, top1=top1, top3=top_three(target, estimates),
                   macro_recall=recall)


def main():
    tables = {name: benchmark(**options) for name, options in MODELS.items()}
    families = sorted(set().union(*(table[GROUP] for table in tables.values())))
    runs = []
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(families)
        for name, rows in tables.items():
            for result in evaluate(rows, order, **MODELS[name]):
                runs.append(dict(model=name, seed=seed, **result))
    runs = pd.DataFrame(runs)
    grouped = runs.groupby(["model", "percent"])[METRICS]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))
    OUTPUT.mkdir(exist_ok=True)
    runs.to_csv(OUTPUT / "runs.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv")


if __name__ == "__main__":
    main()
