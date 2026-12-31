"""Offline checks for matched comparisons. Run from the project root with Python."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
CANDIDATES = ("logistic_regression", "knn", "decision_tree", "random_forest", "xgboost")
SEEDS = (41, 83, 137)


def choices(trials):
    """Compare the original conservative rule and both mean estimators."""
    scores = np.asarray(trials, dtype=float)
    if scores.shape != (5, 5) or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Expected five validation repeats for each of five classifiers.")
    initial = scores[:3]
    distance = np.abs(initial - np.median(initial, axis=0)).mean(axis=1)
    keep = np.argsort(distance, kind="stable")[:2]
    return {
        "default": CANDIDATES[initial[keep].min(axis=0).argmax()],
        "mean3": CANDIDATES[initial.mean(axis=0).argmax()],
        "mean5": CANDIDATES[scores.mean(axis=0).argmax()],
    }


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def verify(name):
    rows = read(name + ".csv")
    methods = ["main", "default", "mean3", "mean5"]
    if name == "previous":
        methods.extend(["cross_study", "cross_panel"])
    studies = defaultdict(dict)
    for row in rows:
        key = row["study"], int(row["seed"])
        assert key[1] not in studies[key[0]]
        trials = [[float(row[f"cv_{repeat}_{c}"]) for c in CANDIDATES] for repeat in (17, 43, 89, 211, 307)]
        for method, pick in choices(trials).items():
            assert row[method] == pick
        scores = {c: float(row[c]) for c in CANDIDATES}
        best = max(scores.values())
        assert row["winner"].split() == [c for c in scores if scores[c] == best]
        for method in methods:
            hit = int(scores[row[method]] == best)
            assert int(row[method + "_hit"]) == hit
            assert abs(float(row[method + "_loss"]) - (best - scores[row[method]])) < 1e-12
        studies[key[0]][key[1]] = row
    assert all(set(splits) == set(SEEDS) for splits in studies.values())
    assert len(studies) == (44 if name == "previous" else 20)
    unique = len({r["split"] for r in rows})
    assert unique == (58 if name == "additional" else len(rows))
    summary = {r["method"]: r for r in read(name + "_summary.csv")
               if r["panel"] in ("previous_combined", "fresh", "distinct")}
    print(name, len(studies), "studies,", unique, "distinct partitions")
    draws = np.random.default_rng(81).integers(0, len(studies), size=(10000, len(studies)))

    def rates(method):
        return np.array([mean(int(r[method + "_hit"]) for r in studies[key].values())
                         for key in sorted(studies)])

    def interval(values):
        return np.percentile(values[draws].mean(axis=1), [2.5, 97.5])

    baseline = rates("default")
    for method in methods:
        hits = [sum(int(s[seed][method + "_hit"]) for s in studies.values()) for seed in SEEDS]
        loss = mean(float(r[method + "_loss"]) for r in rows)
        saved = summary[method]
        assert hits == [int(saved[f"seed_{s}"]) for s in SEEDS]
        observed = rates(method)
        expected = [sum(hits), len(rows), observed.mean(), loss, *interval(observed),
                    (observed - baseline).mean(), *interval(observed - baseline)]
        columns = ["hits", "count", "rate", "regret", "lower", "upper", "diff", "diff_low", "diff_high"]
        np.testing.assert_allclose(expected, [float(saved[c]) for c in columns], atol=1e-12, rtol=0)
        print(f"{method:12} {sum(hits)}/{len(rows)}   {sum(hits)/len(rows):.2%}   {hits}   loss {loss:.5f}")


if __name__ == "__main__":
    verify("previous")
    verify("additional")
    verify("distinct")
