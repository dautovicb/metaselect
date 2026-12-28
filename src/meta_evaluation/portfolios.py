"""Compare fixed classifier subsets and estimate the value of each candidate."""
from itertools import combinations

import pandas as pd

from ..benchmark import ALGORITHMS


def portfolios(scores, folds, families):
    """Select subsets on training tasks. Measure oracle regret on held-out families."""
    best = scores.max(axis=1)
    all_subsets, selections, summary = [], [], []
    for size in range(1, len(ALGORITHMS) + 1):
        losses = {}
        for subset in combinations(ALGORITHMS, size):
            name = " + ".join(subset)
            loss = best - scores[list(subset)].max(axis=1)
            losses[name] = loss
            omitted = set(ALGORITHMS) - set(subset)
            all_subsets.append(dict(size=size, portfolio=name,
                                    omitted=next(iter(omitted)) if len(omitted) == 1 else "",
                                    regret=loss.groupby(families).mean().mean(),
                                    tasks_missing_winner=int((loss > 0).sum())))

        losses = pd.DataFrame(losses)
        held_out = pd.Series(index=scores.index, dtype=float)
        for fold in sorted(folds.unique()):
            test = folds == fold
            # Match the Single Best strategy's task-weighted training objective.
            choice = losses.loc[~test].mean().idxmin()
            held_out.loc[test] = losses.loc[test, choice]
            selections.append(dict(size=size, fold=fold, portfolio=choice))
        summary.append(dict(size=size, oracle_regret=held_out.groupby(families).mean().mean(),
                            tasks_with_winner=int((held_out == 0).sum())))
    return pd.DataFrame(all_subsets), pd.DataFrame(selections), pd.DataFrame(summary)
