"""Optional extra validation for ambiguous training-only recommendations."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import validation
from .benchmark import ALGORITHMS, ROOT
from .meta_evaluation.metrics import candidate_order

GAP = 0.005
MEAN_GAP = 0.01
EXTRA_SEED = 211
DESCRIPTORS = ["n_samples", "n_features", "n_classes", "imbalance_ratio",
               "numeric_ratio", "missing_ratio", "max_fisher_score"]


@dataclass(frozen=True)
class Review:
    scores: np.ndarray
    order: np.ndarray
    finalists: tuple
    extra: tuple
    eligible: tuple
    reason: str


def historical_preference(table, features, *, exclude=()):
    """Estimate typical rank on similar screened families. Use only for independent uploads."""
    sources = pd.read_csv(ROOT / "data" / "screened_history.csv")
    rows = table.merge(sources[["task_id", "dataset_group_id"]],
                       on=["task_id", "dataset_group_id"], validate="many_to_one")
    # Exclude the entire family of a plausible match, including sibling tasks.
    match = (rows.n_features.eq(features["n_features"]) & rows.n_classes.eq(features["n_classes"])
             & rows.n_samples.ge(0.95 * features["n_samples"]))
    banned = set(exclude) | set(rows.loc[match, "dataset_group_id"])
    rows = rows.loc[~rows.dataset_group_id.isin(banned) & rows.status.eq("ok")
                    & rows.macro_f1.between(0, 1)]
    scores = rows.pivot(index="task_id", columns="algorithm", values="macro_f1")
    scores = scores.reindex(columns=ALGORITHMS).dropna()
    if scores.empty:
        return None
    meta = rows.drop_duplicates("task_id").set_index("task_id").loc[scores.index]
    # Compare on percentile scales learned solely from the reference tasks.
    distance = np.zeros(len(meta))
    for name in DESCRIPTORS:
        value = features[name]
        values = meta[name].dropna()
        if pd.isna(value) or values.empty:
            continue
        query = (values.lt(value).sum() + .5 * values.eq(value).sum()) / len(values)
        ranks = (meta[name].rank() - .5) / len(values)
        distance += (ranks.fillna(.5).to_numpy() - query) ** 2
    # Each family contributes one average rank vector and one similarity weight.
    families = meta.dataset_group_id
    ranks = scores.rank(axis=1, pct=True).groupby(families).mean()
    weights = np.exp(-pd.Series(distance, index=meta.index).groupby(families).mean())
    return np.average(ranks, axis=0, weights=weights.loc[ranks.index])


def close_means(scores):
    """Identify candidates within one macro-F1 point of the best mean."""
    return np.flatnonzero(scores.max() - scores <= MEAN_GAP + 1e-12)


def _contenders(trials, scores, ranked, gap):
    # repeated folds share rows, so this measures sensitivity rather than confidence.
    differences = trials[:, ranked[0], None] - trials[:, ranked]
    se = differences.std(axis=0, ddof=1) / np.sqrt(len(trials))
    return ranked[scores[ranked[0]] - scores[ranked] <= np.minimum(gap, se)]


def mean_order(trials):
    """Break near ties by benchmark order without altering the reported macro-F1."""
    means = trials.mean(axis=0)
    order = candidate_order(means)
    if len(trials) == len(validation.SEEDS):
        eligible = close_means(means)
    else:
        eligible = _contenders(trials, means, order, MEAN_GAP)
    winner = eligible.min()
    return np.r_[winner, order[order != winner]]


def review(X, y, categorical, ids, trials):
    """Pass the original training rows and their three score vectors in benchmark order."""
    trials = np.asarray(trials, dtype=float)
    if trials.shape != (len(validation.SEEDS), len(ALGORITHMS)) or not np.isfinite(trials).all():
        raise ValueError("Expected three finite validation scores per candidate.")
    if not X.index.equals(y.index) or y.isna().any():
        raise ValueError("Expected aligned training rows with known labels.")
    base = validation.conservative(trials)
    order = candidate_order(base)
    best = order[0]
    leaders = trials == trials.max(axis=1, keepdims=True)
    close = base[best] - base <= GAP
    if leaders[:, best].all() and close.sum() == 1:
        return Review(base, order, (), (), (), "Clear training winner")

    keep = close | leaders.any(axis=0)
    keep[order[:2]] = True
    indices = np.flatnonzero(keep)
    finalists = tuple(ALGORITHMS[i] for i in indices)
    links = validation.groups(X, categorical, ids)
    labels = np.unique(y, return_inverse=True)[1]
    try:
        with threadpool_limits(limits=1):
            extra = validation.repeat(X, labels, categorical, links, EXTRA_SEED,
                                      expanded=True, algorithms=finalists)
    except MemoryError:
        return Review(base, order, (), (), (), "Extra validation exceeded the memory budget")
    except ValueError as exc:
        # Retain the original result only for known split feasibility failures.
        if not str(exc).startswith(("Need at least", "Too few independent", "n_splits=")):
            raise
        return Review(base, order, (), (), (), "Too few independent rows for five folds")

    scores = base.copy()
    scores[indices] = (trials[:, indices].mean(axis=0) + np.asarray(extra)) / 2
    ranked = indices[candidate_order(scores[indices])]
    order = np.concatenate([ranked, order[~keep[order]]])
    eligible = _contenders(trials, scores, ranked, GAP)
    return Review(scores, order, finalists, tuple(extra), tuple(eligible), "Five-fold recheck")


def preferred_order(result, preference=None):
    """Historical ranks may only decide between statistically close finalists."""
    if len(result.eligible) < 2 or preference is None:
        return result.order
    values = np.asarray(preference)
    if values.shape != (len(ALGORITHMS),) or not np.isfinite(values).all():
        raise ValueError("Expected a finite preference for each algorithm.")
    winner = max(result.eligible, key=lambda i: values[i])
    return np.r_[winner, result.order[result.order != winner]]
