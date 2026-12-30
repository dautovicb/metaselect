"""Compare held-out top-three coverage and sequential pipeline fit costs."""
import numpy as np
import pandas as pd

from ..benchmark import ALGORITHMS
from ..meta_dataset import SPLIT
from .folds import GROUP
from .strategies import STRATEGIES, make_recommender
from .supervised import paired_gain


def most_frequent(scores, folds):
    """Reconstruct the published prior using complete training tasks only."""
    prior = np.empty_like(scores)
    for fold in np.unique(folds):
        test = folds == fold
        model = make_recommender(STRATEGIES["most_frequent"])
        model.fit(scores[~test], scores[~test])
        prior[test] = model.predict(np.zeros((test.sum(), scores.shape[1])))
    return prior


def compare_shortlists(rows, predictions):
    def matrix(data, column):
        return data.pivot(index=SPLIT, columns="algorithm", values=column)[list(ALGORITHMS)]

    scores = matrix(rows, "macro_f1").dropna()
    info = rows.drop_duplicates(SPLIT).set_index(SPLIT).loc[scores.index, [GROUP, "fold"]]
    times = matrix(rows, "fit_seconds").loc[scores.index].to_numpy()
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("Expected positive fit times on every complete task")
    observed = scores.to_numpy()
    winners = observed == observed.max(axis=1, keepdims=True)
    unique = winners & (winners.sum(axis=1, keepdims=True) == 1)
    estimates = {"most_frequent": most_frequent(observed, info.fold.to_numpy())}
    for name, data in predictions.groupby("method", sort=False):
        estimates[name] = matrix(data, "predicted_macro_f1").loc[scores.index].to_numpy()

    details, summaries, recalls = [], [], []
    for method, values in estimates.items():
        order = np.argsort(-values, axis=1, kind="stable")[:, :3]
        included = np.zeros_like(winners)
        np.put_along_axis(included, order, True, axis=1)
        hit = (included & winners).any(axis=1)
        total = times.sum(axis=1)
        cost = (times * included).sum(axis=1)
        tasks = info.assign(method=method, top3=hit.astype(int), all_seconds=total,
                            shortlist_seconds=cost, fraction_saved=1 - cost / total)
        tasks[["first", "second", "third"]] = np.array(ALGORITHMS)[order]
        details.append(tasks.reset_index())
        groups = tasks.groupby(GROUP)[["top3", "fraction_saved"]].mean()
        if method == "most_frequent":
            reference = groups.top3
        gain, low, high = paired_gain(groups.top3, reference)
        summaries.append(dict(method=method, hits=hit.sum(), tasks=len(hit), top3=groups.top3.mean(),
                              gain_vs_most_frequent=gain, ci_low=low, ci_high=high,
                              family_mean_saved=groups.fraction_saved.mean(),
                              total_fraction_saved=1 - cost.sum() / total.sum(),
                              shortlist_seconds=cost.sum(), all_seconds=total.sum()))
        for i, algorithm in enumerate(ALGORITHMS):
            recalls.append(dict(method=method, algorithm=algorithm, included=included[:, i].sum(),
                                unique_wins=unique[:, i].sum(), recovered=(included[:, i] & unique[:, i]).sum()))
    return dict(shortlists=pd.concat(details, ignore_index=True), shortlist_summary=pd.DataFrame(summaries),
                shortlist_recall=pd.DataFrame(recalls))
