# Recommendation results on CC18 and TabZilla

XGBRanker had the lowest mean regret when each dataset family counted equally.
It lost **0.02104 macro-F1** on average relative to the best measured candidate,
compared with 0.02733 for Most Frequent, the strongest simple baseline by this
metric. That is a reduction of 0.00628 macro-F1, or about 23% of the baseline's
regret. Most Frequent had the highest chance of including a winner in its top three.

## Results by dataset family

Each of the 137 families with complete results receives equal weight. Lower
regret is better. Higher top-1, top-3 and NDCG are better.

| Recommender | Mean regret | Top-1 | Top-3 | NDCG |
|---|---:|---:|---:|---:|
| Single Best | 0.02758 | 32.36% | 77.37% | 0.98888 |
| Most Frequent | 0.02733 | 41.85% | **86.50%** | 0.98712 |
| Random Forest classifier | 0.03790 | 34.31% | 81.63% | 0.98483 |
| XGBRegressor | 0.02172 | 42.94% | 81.02% | 0.98903 |
| XGBRanker | **0.02104** | **43.67%** | 82.73% | **0.98981** |

The two learned XGBoost methods were close. They recommended the same candidate
on 99 of 160 tasks. On another nine tasks their different choices tied. Each
method beat the other on 26 tasks. When each task receives equal weight,
XGBRegressor leads with 0.02106 regret and 71 exact wins, compared with
0.02137 and 70 for XGBRanker. The ordering depends on how much weight related
tasks receive. These small differences do not establish a reliable winner.

Single Best chose Random Forest in folds 1, 2, 3 and 5, and XGBoost in fold 4.
Most Frequent chose XGBoost in every fold. Both baselines used only the other
four folds to make each choice. See the [individual recommendations](per_split.csv)
and [both weightings](summary.csv).

## Training and testing

We refit the [same five strategies](settings.json) for each of five held-out
folds. All 168 tasks were assigned by family before excluding incomplete
comparisons. None of the 145 families appeared in more than one fold.
The [17 failed runs](exclusions.csv) affected eight tasks, leaving 160 tasks
for recommendation metrics. Each was evaluated once per method.

| Held-out fold | All held-out tasks | Complete test tasks | Complete training tasks | Training rows for XGBRegressor |
|---|---:|---:|---:|---:|
| 1 | 34 | 32 | 128 | 660 |
| 2 | 34 | 33 | 127 | 654 |
| 3 | 34 | 31 | 129 | 660 |
| 4 | 33 | 32 | 128 | 659 |
| 5 | 33 | 32 | 128 | 659 |

The baselines and XGBRanker used complete training tasks. Each ranker query
contained five candidates. XGBRegressor used all measured training scores,
including those on partially observed tasks. It produced [840 predictions](predictions.csv).
Across the 823 measured candidates, [pooled MAE was 0.17242 and RMSE was 0.21330](score_errors.csv).
The [800 ranker scores](rankings.csv) express relative preference within each
complete task.

The [original CC18 results](../full/summary.csv) used a different set of test
tasks and family assignments. A comparison across these reports cannot isolate
the effect of more training data. Issue [#30](https://github.com/dautovicb/metaselect/issues/30)
addresses that question.

Run `python -m src.meta_evaluation --expanded` from the repository root.
The [protocol](../../../meta-evaluation-protocol.md) defines the metrics,
preprocessing, ties and folds.
