"""Check the saved validation rankings with python -m results.stability.replay."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import validation
from src.benchmark import ALGORITHMS

ROOT = Path(__file__).resolve().parent
SEEDS = [41, 83, 137]


def choices(rows):
    columns = [f"cv_{seed}_{name}" for seed in validation.SEEDS for name in ALGORITHMS]
    trials = rows[columns].to_numpy().reshape(len(rows), len(validation.SEEDS), len(ALGORITHMS))
    assert np.all((0 <= trials) & (trials <= 1))
    names = np.array(ALGORITHMS)
    return pd.DataFrame({
        "default": [names[validation.conservative(t).argmax()] for t in trials],
        "mean3": names[trials.mean(axis=1).argmax(axis=1)],
    }, index=rows.index)


def summary(rows):
    actual = rows[list(ALGORITHMS)].to_numpy()
    assert np.all((0 <= actual) & (actual <= 1))
    for method, picks in choices(rows).items():
        assert picks.equals(rows[method])
        selected = [ALGORITHMS.index(name) for name in picks]
        loss = actual.max(axis=1) - actual[np.arange(len(rows)), selected]
        print(f"{method} {(loss == 0).sum()}/{len(rows)}, mean loss {loss.mean():.5f}")


if __name__ == "__main__":
    rows = pd.read_csv(ROOT / "fresh.csv", index_col=["study", "seed"]).sort_index()
    studies = pd.read_csv(ROOT / "sources.csv").study
    assert rows.index.equals(pd.MultiIndex.from_product([sorted(studies), SEEDS]))
    print("Original")
    summary(rows)
    changes = pd.read_csv(ROOT / "performance.csv", index_col=["study", "seed"])
    for mode in ("frozen", "live"):
        changed = changes[changes["mode"] == mode]
        previous = rows.loc[changed.index]
        assert previous.split.eq(changed.split).eq(mode == "frozen").all()
        if mode == "frozen":
            assert previous[list(ALGORITHMS)].equals(changed[list(ALGORITHMS)])
        rows.update(changed)
        print(mode)
        summary(rows)
