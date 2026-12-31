"""Run from the repository root with python -m results.stability.replay."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import adaptive, validation
from src.benchmark import ALGORITHMS

ROOT = Path(__file__).resolve().parent
SEEDS = [41, 83, 137]
METHODS = ["default", "mean3", "mean5", "near_ties", "paired"]


def choices(rows):
    columns = [f"cv_{seed}_{name}" for seed in (*validation.SEEDS, *validation.EXPANDED_SEEDS)
               for name in ALGORITHMS]
    trials = rows[columns].to_numpy().reshape(len(rows), 5, 5)
    if not ((0 <= trials) & (trials <= 1)).all():
        raise ValueError("Missing or invalid validation scores")
    records = []
    for scores in trials:
        initial = scores[:3]
        means = initial.mean(axis=0)
        expand = len(adaptive.close_means(means)) > 1
        picks = [validation.conservative(initial).argmax(), means.argmax(), scores.mean(axis=0).argmax(),
                 adaptive.mean_order(initial)[0], adaptive.mean_order(scores if expand else initial)[0]]
        records.append([*(ALGORITHMS[i] for i in picks), 95 if expand else 45])
    return pd.DataFrame(records, columns=[*METHODS, "paired_fits"], index=rows.index)


def summary(rows):
    rows = rows.sort_values(["study", "seed"])
    count = rows.study.nunique()
    assert rows.seed.tolist() == SEEDS * count
    assert rows.groupby("study").split.nunique().eq(3).all()
    actual = rows[list(ALGORITHMS)].to_numpy()
    assert ((0 <= actual) & (actual <= 1)).all()
    picks = choices(rows)
    for name in picks.columns.intersection(rows.columns):
        assert (picks[name] == rows[name]).all(), name
    # keep all three splits of each sampled study together across methods.
    draws = np.random.default_rng(81).integers(count, size=(10_000, count))
    records = []
    for method in METHODS:
        selected = [ALGORITHMS.index(pick) for pick in picks[method]]
        loss = actual.max(axis=1) - actual[np.arange(len(rows)), selected]
        hits = (loss == 0).reshape(count, 3)
        rates = hits.mean(axis=1)
        if method == "default":
            baseline = rates
        low, high = np.percentile(rates[draws].mean(axis=1), [2.5, 97.5])
        diff = rates - baseline
        lower, upper = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        fits = picks.paired_fits.mean() if method == "paired" else 95 if method == "mean5" else 45
        stable = (hits.mean(axis=0) >= .70).all() and low >= .70
        records.append([method, *hits.sum(axis=0), hits.sum(), len(rows), hits.mean(), low, high,
                        diff.mean(), lower, upper, loss.mean(), fits, stable])
    return pd.DataFrame(records, columns=["method", "seed_41", "seed_83", "seed_137", "hits", "total",
                                          "rate", "low", "high", "gain", "gain_low", "gain_high",
                                          "regret", "mean_fits", "stable_70"])


if __name__ == "__main__":
    matched = ROOT.parent / "matched"
    for path in (matched / "previous.csv", matched / "distinct.csv", ROOT / "fresh.csv"):
        rows = pd.read_csv(path)
        if path.name == "fresh.csv":
            assert set(rows.study) == set(pd.read_csv(ROOT / "sources.csv").study)
        print(path.stem)
        print(summary(rows).to_string(index=False, float_format="{:.5f}".format))
