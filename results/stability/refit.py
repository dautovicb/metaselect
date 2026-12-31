"""Rebuild the 36-study panel with python -m results.stability.refit OUTPUT."""
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src import validation
from src.benchmark import ALGORITHMS
from src.pipelines import build_pipeline

from .replay import ROOT, SEEDS, choices, summary


def evaluate(source, path, *, assess):
    if not path.exists():
        with urlopen(source.source, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
        raise ValueError(f"Source changed for {source.study}")

    features = source.features.split()
    columns = [source.target, *features, *source.group.split()]
    frame = pd.read_csv(path).dropna(subset=columns).reset_index(drop=True)
    X, y = frame[features], frame[source.target].astype(str)
    ids = frame[source.group] if source.group else None
    links = validation.groups(X, [], ids)
    for seed in SEEDS:
        if len(np.unique(links)) == len(X):
            train, test = train_test_split(np.arange(len(y)), stratify=y, test_size=.2, random_state=seed)
        else:
            train, test = next(validation.group_folds(y, links, 5, seed))
        assert set(links[train]).isdisjoint(links[test])
        x, labels = X.iloc[train], y.iloc[train]
        validation.check_target(x, labels)
        assert set(labels) == set(y)
        split = hashlib.sha256(np.sort(test).astype("<i8").tobytes()).hexdigest()
        row = {"study": source.study, "seed": seed, "split": split, "train": len(train), "test": len(test)}
        if assess:
            for name in ALGORITHMS:
                model = build_pipeline(name).fit(x, labels)
                row[name] = f1_score(y.iloc[test], model.predict(X.iloc[test]), labels=model.classes_,
                                     average="macro", zero_division=0)
        else:
            groups = ids.iloc[train] if ids is not None else None
            for expanded, seeds in [(False, validation.SEEDS), (True, validation.EXPANDED_SEEDS)]:
                scores = validation.repeat_scores(x, labels, [], groups, expanded=expanded)
                for repeat, values in zip(seeds, scores, strict=True):
                    for name, value in zip(ALGORITHMS, values, strict=True):
                        row[f"cv_{repeat}_{name}"] = value
        yield row


def refit(folder):
    folder.mkdir(parents=True, exist_ok=False)
    sources = pd.read_csv(ROOT / "sources.csv").fillna("")

    def panel(assess):
        return pd.DataFrame(row for source in sources.itertuples()
                            for row in evaluate(source, folder / f"{source.study}.csv", assess=assess))

    # lock every decision before any assessment model sees the test features.
    trials = panel(False)
    decisions = trials.join(choices(trials))
    decisions.to_csv(folder / "decisions.csv", index=False)
    result = decisions.merge(panel(True), how="outer", validate="one_to_one")
    print(summary(result).to_string(index=False))
    result.to_csv(folder / "fresh.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        refit(Path(sys.argv[1]))
