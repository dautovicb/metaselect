"""Run from the repository root with python -m results.stability.replay."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import validation
from src.benchmark import ALGORITHMS

ROOT = Path(__file__).resolve().parent
SEEDS = [41, 83, 137]
METHODS = ["default", "mean3", "mean5", "near_ties", "paired"]


def training_scores(rows, seeds):
    columns = [f"cv_{seed}_{name}" for seed in seeds for name in ALGORITHMS]
    trials = rows[columns].to_numpy().reshape(len(rows), len(seeds), len(ALGORITHMS))
    if not ((0 <= trials) & (trials <= 1)).all():
        raise ValueError("Missing or invalid validation scores")
    return trials


def choices(rows):
    trials = training_scores(rows, (*validation.SEEDS, *validation.EXPANDED_SEEDS))
    records = []
    for scores in trials:
        initial = scores[:3]
        means = initial.mean(axis=0)
        close = np.flatnonzero(means.max() - means <= .01 + 1e-12)
        expand = len(close) > 1
        full = scores.mean(axis=0)
        paired = means.argmax()
        if expand:
            differences = scores[:, full.argmax(), None] - scores
            se = differences.std(axis=0, ddof=1) / np.sqrt(len(scores))
            paired = np.flatnonzero(full.max() - full <= np.minimum(.01, se))[0]
        picks = [validation.conservative(initial).argmax(), means.argmax(), full.argmax(), close[0], paired]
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


def check_ranking(rows):
    """Check the primary pick, then report exploratory two-candidate coverage separately."""
    trials = training_scores(rows, validation.SEEDS)
    actual = rows[list(ALGORITHMS)].to_numpy()
    assert ((0 <= actual) & (actual <= 1)).all()
    best = actual.max(axis=1)
    for name, scores in [("default", [validation.conservative(t) for t in trials]),
                         ("mean3", trials.mean(axis=1))]:
        order = np.argsort(-np.asarray(scores), axis=1, kind="stable")
        assert (np.array(ALGORITHMS)[order[:, 0]] == rows[name]).all()
        top = np.take_along_axis(actual, order[:, :2], axis=1)
        first = (top[:, 0] == best).sum()
        either = (top.max(axis=1) == best).sum()
        print(f"{name} first {first}/{len(rows)}, top two {either}/{len(rows)}")


if __name__ == "__main__":
    matched = ROOT.parent / "matched"
    sources = set(pd.read_csv(ROOT / "sources.csv").study)
    for path in (matched / "previous.csv", matched / "distinct.csv", ROOT / "fresh.csv"):
        rows = pd.read_csv(path)
        if path.name == "fresh.csv":
            assert set(rows.study) == sources
        print(path.stem)
        print(summary(rows).to_string(index=False, float_format="{:.5f}".format))
        check_ranking(rows)
    dashboard = pd.read_csv(ROOT / "dashboard.csv")
    assert set(dashboard.study) == sources and dashboard.study.is_unique
    assert dashboard.seed.eq(42).all()
    assert dashboard.merge(rows, on=["study", "split"]).empty
    print("Dashboard seed 42")
    check_ranking(dashboard)

    # the performance check refit the first three repeats and kept unchanged scores in place.
    changes = pd.read_csv(ROOT / "performance.csv")
    current = pd.concat([rows, dashboard]).set_index(["study", "seed"], verify_integrity=True)
    for mode in ("frozen", "live"):
        changed = changes[changes["mode"] == mode].set_index(["study", "seed"], verify_integrity=True)
        previous = current.loc[changed.index]
        assert (previous.split.eq(changed.split) == (mode == "frozen")).all()
        current.update(changed)
        print(mode)
        demo = current.index.get_level_values("seed") == 42
        check_ranking(current[~demo])
        print("Dashboard seed 42")
        check_ranking(current[demo])
