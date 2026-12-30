# Experiment history and findings

## 1. Establishing a reliable benchmark

Before comparing recommenders, we checked that every classifier used the intended rows, that the recorded predictions reproduced the scores and that resuming an interrupted batch preserved its completed work.

| Stage | Check | Outcome recorded in the original reports |
|---|---|---|
| Single task | Retrain five pipelines on OpenML task 3, kr-vs-kp | All 3,200 predictions matched. All five score differences were within 10⁻¹². Resuming preserved five observations. |
| Pilot | Recompute scores from 36,000 predictions and verify row positions | All 50 fits succeeded across ten tasks. Every score matched and resume left results unchanged. |
| CC18 | Run all five algorithms across 72 tasks | 358 of 360 attempts succeeded. XGBoost timed out on tasks 167121 and 167124. |
| TabZilla extension | Run 480 additional pairs in two Colab sessions | 94 archived holdouts passed checksum verification and all 465 successful scores were recovered from predictions. Two tasks exceeded memory before split archival. |

These historical checks come from the original single-dataset, pilot, CC18 and TabZilla reports. The [saved evaluation snapshots](../results/history/README.md) retain fold assignments, recommendations and summaries. The [collection audit](dataset-collection.md) explains how the extension was selected.

## 2. Comparing recommendation strategies

We first compared two rules that choose the same classifier for every task in a fold with three models that use dataset characteristics. A random forest predicts the winning label, a regressor estimates each candidate’s score and a ranker learns preferences among candidates from the same task.

| Family-weighted regret ↓ | [Pilot](../results/history/pilot/summary.csv) · 6 families | [CC18](../results/history/cc18/summary.csv) · 57 families | [Expanded](../results/baseline/summary.csv) · 137 families |
|---|---:|---:|---:|
| Single Best | 0.03853 | **0.01091** | 0.02758 |
| Most Frequent | 0.04785 | 0.01429 | 0.02733 |
| Random forest winner classifier | 0.04365 | 0.02387 | 0.03790 |
| XGBRegressor | 0.01730 | 0.01301 | 0.02172 |
| XGBRanker | **0.00909** | 0.01675 | **0.02104** |

The leading method changed with the task population. Six pilot families give little evidence about generalization. Single Best led on CC18, while the learned ranker led on the expanded set. Because both the training and test populations changed, these columns cannot isolate the effect of additional training data.

## 3. How much does the training set matter?

The [learning curves](../results/learning_curves/README.md) hold each test fold fixed. For each of 20 shuffled family orders we retrained on nested subsets of 10%, 20%, 40%, 60%, 80% and 100% of eligible training families.

| Mean regret ↓ | 40% | 80% | 100% |
|---|---:|---:|---:|
| Ranker with Fisher scores | 0.02481 | 0.02265 | 0.01949 |
| Regressor with mutual information (MI) | 0.02222 | 0.02076 | 0.01690 |
| Regressor with Fisher scores | 0.02404 | 0.02490 | 0.02324 |

The Fisher ranker improved at every step. Fisher regression varied less consistently. At 100% every ordering includes the same families, so zero variation across seeds is expected. The experiment supports collecting more independent families, but cannot quantify the gain beyond this collection.

## 4. Which information helps?

The [supervised experiment](../results/supervised/README.md) added four MI summaries, two Fisher summaries or all six to the 14 original descriptors. MI measures dependence between individual predictors and the label. Fisher scores measure how much numeric variation lies between classes.

| Mean regret ↓ | Original | With MI | With Fisher | With both |
|---|---:|---:|---:|---:|
| Regression | 0.02172 | **0.01690** | 0.02324 | 0.01780 |
| Ranking | 0.02104 | 0.02199 | **0.01949** | 0.02048 |

MI regression saved 0.01042 macro-F1 against Most Frequent, with a paired 95% interval of [0.00154, 0.02115]. The corresponding interval for Fisher ranking included zero. Every comparison with the same model’s original descriptors also included zero. The reference method matters when interpreting an improvement.

The [ablation study](../results/ablation/README.md) addressed two different questions. Shuffling the class distribution descriptors at prediction time increased the original ranker’s regret by 0.00389. Retraining without them increased it by 0.00608. In contrast, shuffling maximum MI increased the MI regressor’s regret by 0.00913, yet retraining without it cost only 0.00025. The remaining features could recover much of that information.

## 5. Alternative ways to choose a classifier

| Approach | Design | Result and interpretation |
|---|---|---|
| [Pairwise voting](../results/pairwise/README.md) | Fit one forest per classifier pair, omit ties and optionally weight by the absolute macro-F1 gap | With MI, weighting lowered regret from 0.01931 to 0.01771. The paired interval included zero. |
| [Portfolios](../results/pairwise/portfolios.csv) | Search all 31 nonempty subsets on training folds | Random forest and XGBoost covered 112 of 160 winners. Choosing the better measured member after seeing outcomes gives an optimistic bound of 0.00790 regret. |
| [Landmarking](../results/landmarking/README.md) | Add five validation scores from inexpensive models on up to 2,000 training rows | Regret rose from 0.01690 to 0.02048 for regression and fell from 0.01771 to 0.01696 for weighted voting. Both paired intervals included zero. |

The weighted MI voter missed all 14 unique KNN wins. A strong average can therefore conceal systematic errors on tasks where a less frequently selected algorithm excels.

## 6. Does hyperparameter tuning change the decision?

We selected configurations on inner family folds, then evaluated on each outer fold. This table compares the same regret objective across model families. Each linked report also evaluates other objectives.

| Model | Fixed regret ↓ | Regret after tuning for regret ↓ |
|---|---:|---:|
| [MI regression](../results/tuning/README.md) | 0.01690 | 0.02368 |
| [Fisher regression](../results/fisher_tuning/README.md) | 0.02324 | 0.02063 |
| [Fisher ranking](../results/ranker_tuning/README.md) | 0.01949 | 0.02333 |

The tuned Fisher regressor improved on its own fixed settings. Its fixed version still provided the highest top-three coverage among Fisher regressors. Tuning MI regression for prediction error reduced RMSE from 0.16936 to 0.16706 while increasing regret to 0.02111. Better score estimates do not necessarily preserve the order of close candidates.

## 7. Translating the evidence into the application

The dashboard prioritizes exact first choices with the fixed Fisher ranker (50.12% top-1). It displays MI regression estimates because the ranker's output expresses relative preference. The MI regressor’s pooled absolute error averaged 0.12776 macro-F1, so the two-point trade-off threshold cannot guarantee a two-point measured difference.

The [time model](../results/training_time/README.md) predicted 71.9% of successful fits within a factor of two, compared with 33.4% for the per-classifier median. Separately, the [fit-time calculation](evaluation-protocol.md#fit-time-comparison) estimates the cost of following the first choice. A local comparison still incurs all five fits.

The next test should freeze these decisions before evaluating on new families. Repeated within-task splits would also help distinguish stable winners from choices sensitive to one partition.
