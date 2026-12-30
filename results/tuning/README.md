# Does tuning improve classifier selection?

**Keep the fixed XGBRegressor + mutual information settings for now.** Tuning for score prediction reduced RMSE by 0.00229. Both tuning procedures put a winner in the top three more often, but they missed more first choices and had higher average regret.

| Selection rule | RMSE ↓ | MAE ↓ | Mean regret ↓ | Top-1 ↑ | Top-3 ↑ | NDCG ↑ | Macro recall ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0.16936 | 0.12776 | 0.01690 | 47.93% | 80.17% | 0.99066 | 25.69% |
| Minimum inner RMSE | 0.16706 | 0.12677 | 0.02111 | 40.63% | 85.28% | 0.98917 | 20.31% |
| Minimum inner regret | 0.17185 | 0.12949 | 0.02368 | 45.74% | 86.25% | 0.98988 | 24.19% |

The paired 95% intervals for the **increase** in regret relative to fixed settings were −0.00004 to +0.00959 for RMSE tuning and −0.00063 to +0.01731 for regret tuning. Both include zero. The [summary](summary.csv) uses the opposite sign, regret saved. These intervals use 5,000 paired family bootstrap draws with seed 42, conditional on the saved folds. They do not account for earlier choices of features or models on this benchmark.

## Where recommendations went wrong

All three policies missed the same 47 unique wins by logistic regression, KNN and decision trees. The regret-tuned policy picked logistic regression four times and decision trees twice. Its largest miss was task 146065 (monks-problems-2), where logistic regression scored 0.37629 and XGBoost scored 0.92857. The fixed model chose XGBoost. Even excluding that family in a sensitivity check, mean regret was 0.01980 for regret tuning and 0.01703 for fixed settings.

The [winner breakdown](winner_recall.csv) counts only strict winners for recall and all recommendations for selection counts. Macro recall averages the five per-classifier recalls equally. The 95th percentile and worst regret in the summary use individual tasks.

## Protocol

1. Keep the original 14 descriptors, four mutual information summaries, classifier identity and published five family folds. No landmark scores or timing inputs enter the model.
2. Set one outer fold aside. Rotate through the remaining four folds, training on three and validating on one. Fit imputation and scaling inside each training partition. Pool squared errors over successful inner validation runs, including partial tasks. Compute regret on complete tasks, averaging first within each family and then across families. The published benchmark has one split per task.
3. Select independently by minimum RMSE and minimum regret. Break exact ties by fewer trees, then lower depth, then grid order. Fit each selected configuration and the fixed configuration on all four training folds. Score each once on the outer fold. Repeat for every outer fold.
4. Pool prediction errors over 823 measured runs. For regret, top-1, top-3 and NDCG, weight each of the 137 families equally across 160 complete tasks. Ties in predicted scores follow benchmark classifier order.

| Parameter | Fixed | Grid |
|---|---:|---|
| Boosting rounds | 100 | 50, 100, 200, 400 |
| Maximum depth | 3 | 2, 3, 4, 5, 6 |
| Learning rate | 0.05 | 0.01, 0.05, 0.1 |
| Minimum child weight | 1 | 1, 3, 5 |
| L2 penalty | 1 | 1, 5, 10 |

All 540 configurations use squared error, histogram trees, seed 42 and one thread per model. The search evaluates 10,800 configuration-fold combinations using 2,700 inner fits. Each 400-tree model also supplies predictions from its first 50, 100 and 200 trees. The two objectives share predictions. No early stopping is used. Each tuning procedure selected a different configuration in each outer fold.

## Training diagnostics

The [curves](curves.csv) extend the fixed model to 500 rounds. Averaging the five fold curves equally, held-out RMSE reached its minimum at round 92. From round 100 to 500, training RMSE fell from 0.08054 to 0.04541 while held-out RMSE rose from 0.16852 to 0.17187. This is consistent with overfitting at higher tree counts. The dashboard uses 100 rounds. These curves are descriptive and never select parameters. Their equal-fold averaging differs from the pooled and family-weighted summaries above.

## Reproduction

Run `python -m src.meta_evaluation.tuning --jobs 5` from the repository root. Use fewer workers to reduce CPU usage. The experiment runs offline and leaves the Upload settings unchanged. Open **Recommenders → Grid search and training diagnostics** for the learning curves, grid heatmaps, selected parameters and winner recall.

Inspect [inner scores](inner_scores.csv), [selected settings](selected.csv), [outer predictions](predictions.csv) and [per-task metrics](per_split.csv). Missing observed scores belong to unsuccessful classifier runs and never enter training or RMSE.
