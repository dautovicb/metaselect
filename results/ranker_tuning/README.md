# Tuning XGBRanker with Fisher scores

The fixed ranker retained the highest top-1, top-3 and macro winner recall and the lowest mean regret among the four ranker strategies. Tuning increased the number of logistic regression and decision tree wins recovered in some cases. None recovered a unique KNN win. The dashboard uses the fixed Fisher ranker for ordering and a separate XGBRegressor with mutual information for absolute score estimates. Selecting by that regressor alone gave 0.01690 mean regret on the same families.

| Selection rule | Top-1 | Top-3 | Mean regret | NDCG | Macro recall |
|---|---:|---:|---:|---:|---:|
| Fixed | 50.12% | 86.01% | 0.01949 | 0.99077 | 27.72% |
| Maximize top-1 | 47.20% | 85.64% | 0.02183 | 0.98982 | 26.40% |
| Minimize regret | 44.77% | 82.36% | 0.02333 | 0.98895 | 23.69% |
| Maximize macro recall | 43.92% | 82.36% | 0.02597 | 0.98957 | 25.62% |

## Which winners did each strategy recognize?

Each cell shows unique wins recovered out of all recommendations for that classifier. The second column gives the total opportunities for a unique win. For example, macro recall tuning selected logistic regression ten times and recovered two of its 24 unique wins.

| Classifier | Unique wins | Fixed | Top-1 | Regret | Macro recall |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 24 | 1/5 | 2/5 | 0/2 | 2/10 |
| KNN | 14 | 0/1 | No picks | No picks | 0/5 |
| Decision tree | 9 | 0/2 | 0/1 | 0/1 | 1/4 |
| Random forest | 40 | 23/66 | 21/68 | 22/82 | 15/61 |
| XGBoost | 52 | 40/86 | 37/86 | 33/75 | 37/80 |

Both top-1 and macro recall tuning recovered logistic regression on tasks 9956 and 125921. The fixed ranker recovered only 9956. Macro recall tuning also picked the winning decision tree on task 9890. It lost eight random forest and three XGBoost wins relative to fixed settings.

## Evaluation

We used the [same 540-setting grid and nested family folds](../tuning/README.md) as the regressor experiment. XGBRanker uses the pairwise ranking objective, the original 14 features, two Fisher summaries and classifier identity. Each complete task forms one query with five candidates in benchmark order. Incomplete tasks are excluded throughout. The ranker's relative scores have no direct macro-F1 interpretation.

Each outer fold was held out while the other four rotated through inner validation. Imputation and scaling were fitted on each training partition. We pooled the four inner validation predictions for each configuration and selected independently for each objective. Ties prefer fewer trees, then shallower trees, then grid order. The fixed ranker has 100 trees, depth 3, learning rate 0.05, minimum child weight 1 and L2 penalty 1.

Top-1 counts tied winners. Top-1, top-3, NDCG and mean regret weight each of 137 families equally over 160 tasks. Macro recall counts only strict wins, pools tasks across folds, and averages the five classifier recalls equally. This avoids undefined recall in individual folds missing a classifier's unique wins.

The paired 95% bootstrap intervals for regret saved relative to fixed settings were [−0.00619, +0.00090] for top-1 tuning, [−0.01118, +0.00320] for regret tuning and [−0.01222, −0.00165] for macro recall tuning. These exploratory intervals use 5,000 family draws with seed 42. They condition on the existing folds and do not adjust for prior experiments or multiple comparisons.

The diagnostic curves extend the fixed ranker to 500 rounds. From round 100 to 500, training top-1 rose from 70.4% to 84.4% while held-out top-1 fell from 49.8% to 44.9%, consistent with overfitting. These numbers average the five folds equally, which differs slightly from the family-weighted summary. No outer learning curve was used for tuning.

## Reproduction

Run `python -m src.meta_evaluation.tuning --ranker --jobs 5` offline. On **Recommenders**, open **Grid search and training diagnostics** and choose **XGBRanker + Fisher**.

See the [summary](summary.csv), [winner counts](winner_recall.csv), [inner grid scores](inner_scores.csv), [selected parameters](selected.csv), [outer predictions](predictions.csv), [per-task results](per_split.csv) and [learning curves](curves.csv).
