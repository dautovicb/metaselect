# Which dataset features help select a classifier?

The original 14-feature ranker benefited most from keeping the **class distribution** features together. For the regressor, **maximum mutual information** mattered most when predicting with a fitted model. Retraining without that one feature recovered nearly all the lost performance.

## What changes when we remove information?

Regret is the gap between the best available macro-F1 and the recommended classifier's macro-F1. Lower is better. Each row below compares a model with its own full feature set. A positive change means the recommendation got worse.

| Model | Feature or group | Original regret | Change after shuffling | Change after retraining without it | 95% interval for retraining change |
|---|---|---:|---:|---:|---:|
| Original ranker | Class distribution | 0.02104 | +0.00389 | +0.00608 | +0.00104 to +0.01180 |
| Original ranker | Mean absolute correlation | 0.02104 | +0.00272 | +0.00469 | −0.00105 to +0.01193 |
| Ranker with Fisher scores | Predictor statistics | 0.01949 | +0.00189 | +0.00603 | +0.00190 to +0.01131 |
| Ranker with Fisher scores | Both Fisher scores | 0.01949 | +0.00221 | +0.00156 | −0.00199 to +0.00515 |
| Regressor with mutual information | Maximum mutual information | 0.01690 | +0.00913 | +0.00025 | −0.00231 to +0.00254 |
| Regressor with mutual information | All four mutual information features | 0.01690 | +0.01049 | +0.00481 | −0.00152 to +0.01217 |

The regressor illustrates why both tests matter. Its predictions depended heavily on maximum mutual information. When we removed that feature and retrained, regret rose only to 0.01716. Removing all four summaries raised it to 0.02172. Other features may provide overlapping information. The interval for removing all four includes zero, so the size and direction of the benefit remain uncertain.

The [complete results](summary.csv) include all 48 individual removals and 14 group removals. Each model has a reference row marked `none`. The regret, top-1, top-3 and NDCG columns describe the retrained model or its reference. The two delta columns measure changes in regret.

## How to reproduce the experiment

Run `python -m src.meta_evaluation.ablation` from the project root. The [experiment](../../src/meta_evaluation/ablation.py) uses saved benchmark scores and training features. It fits the recommenders again using the [same five folds](../baseline/folds.csv) and hyperparameters. The base classifiers stay fixed.

1. **Permutation importance.** Fit the full model on four folds. Within the held-out fold, randomly exchange a feature between complete tasks 30 times. All five candidate rows for a task receive the same replacement. When shuffling a group, take all its values from the same donor task. Keep algorithm identity fixed. Average the change in regret over repetitions.
2. **Ablation.** Remove one feature or group from both training and test inputs. Fit preprocessing and the model again in each training fold. Compare held-out regret with the full model on the same families.

Both tests score 160 complete tasks and give each of 137 dataset families equal weight. The regressor can also learn from successful candidates on incomplete training tasks. The rankers require complete training tasks.

| Group | Features |
|---|---|
| Dimensions | Training row count, predictor count and their dimensionality ratio |
| Missingness | Fraction of missing cells, fraction of affected predictors and largest missing fraction in one predictor |
| Class distribution | Class count, majority and minority proportions, imbalance ratio and class entropy |
| Predictor statistics | Numeric fraction, mean absolute skewness and mean absolute correlation |
| Information | Mean, maximum, standard deviation and normalized mean mutual information |
| Fisher | Mean and maximum Fisher score |

## Limits

Permutation can produce unrealistic combinations of correlated features. Retraining lets a model adapt, and its tree structure can change substantially. The intervals use 5,000 paired bootstrap samples of dataset families with seed 42, conditional on the saved folds. They do not correct for multiple comparisons. We chose the two supervised variants after inspecting [earlier results](../supervised/README.md) on these same families. Treat the findings as exploratory and validate any proposed feature reduction on independent families.
