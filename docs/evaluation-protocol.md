# Evaluating classifier recommendations

## Two levels of holdout

1. **Within a task**, the [base benchmark](../benchmark-protocol.md) fits preprocessing and classifiers on the training rows. It measures macro-F1 on the remaining rows. Macro-F1 gives each class equal weight. All dataset descriptors used for recommendation come from training rows.
2. **Across tasks**, the recommender learns from other families. For each of five folds we hold out every task in the test families, fit the meta-model on the remainder and compare its choices against the recorded benchmark scores. No held-out family supplies an outcome for training that fold.

[Fold assignment](../src/meta_evaluation/folds.py) sorts families by decreasing task count, breaking size ties by group ID. It places each family in the least populated fold, taking the first tied fold. We assign all 145 families before checking completeness. The [published plan](../results/baseline/folds.csv) has 34, 34, 34, 33 and 33 tasks, of which 32, 33, 31, 32 and 32 allow five-way evaluation.

## Training and comparison populations

| Method | Training information in the other four folds |
|---|---|
| Single Best | Mean macro-F1 by classifier on complete tasks |
| Most Frequent | Frequency of each classifier winning a complete task |
| Random forest winner classifier | Descriptors mapped to the winning classifier on complete tasks |
| XGBRanker | Groups of five candidates with observed macro-F1 as relevance |
| XGBRegressor | Every measured candidate, including successes on partial tasks |
| Fit-time regressor | Successful candidates with finite positive fit times |

[Preprocessing](../src/meta_evaluation/__init__.py) fits median imputation and standardization on the training fold. Classifier identity is appended for candidate-level models. In [winner classification](../src/meta_evaluation/strategies.py), a training tie goes to the first candidate in benchmark order. The order is logistic regression, KNN, decision tree, random forest and XGBoost. Equal predicted values preserve that order.

All headline selection metrics use the same 160 complete tasks in 137 families. A missing score could have been the best, so a partial comparison cannot establish a five-way winner.

## Reading the metrics

For each task, let the highest measured macro-F1 be 0.90. If the first choice scores 0.85 and the second scores 0.90, regret is 0.05, top-1 is zero and top-3 is one. Any classifier tied at the maximum receives credit at evaluation.

- **Family average** takes the mean within each family, then the mean over families. A family with four tasks has the same total weight as a family with one. The baseline CSV calls this `group_macro`. Its `task_macro` rows weight each task equally.
- **NDCG** discounts each measured score at rank *r* by dividing it by log₂(*r* + 1), then divides the sum by the ideal ordering's sum. An all-zero task receives 1.
- **Macro winner recall** averages the five classifier-specific recovery rates on tasks with a unique winner. This reveals methods that rarely recover less common winners.
- **Pooled MAE and RMSE** measure errors of absolute score estimates over measured candidate rows. A ranker's relevance values have no macro-F1 scale.

See the [metric implementation](../src/meta_evaluation/metrics.py) and [baseline settings](../results/baseline/settings.json).

## Model selection and uncertainty

The tuning experiments select settings using inner family folds within the outer training set. The outer fold evaluates the selected configuration once. A separate search objective can therefore select a different configuration for each fold.

The [supervised comparison](../results/supervised/README.md) uses 5,000 paired family bootstrap draws with seed 42. Each draw resamples families with replacement and preserves both methods’ results for each selected family. Positive regret saved means lower regret for the new method. The [ablation report](../results/ablation/README.md) instead reports the increase after removal. Intervals condition on the saved folds. They do not account for exploring many variants or choosing a dashboard model after seeing these results.

## Fit-time comparison

To estimate the cost of following the Fisher ranker, match the fixed model’s held-out first choice to its measured fit time on each complete task. Run this from the repository root.

```python
import pandas as pd

runs = pd.read_csv("data/meta_dataset.csv")
choices = pd.read_csv("results/ranker_tuning/per_split.csv").query("method == 'fixed'")
keys = ["task_id", "split_id"]
pairs = choices[keys + ["recommendation"]].merge(runs, on=keys, validate="one_to_many")
chosen = pairs.loc[pairs.algorithm == pairs.recommendation]
assert len(choices) == len(chosen) == 160 and len(pairs) == 800
selected = chosen.fit_seconds.sum()
total = pairs.fit_seconds.sum()
print(f"{selected:.2f} / {total:.2f} seconds, {1 - selected / total:.2%} avoided")
```

The first choices took 2,910.96 of 7,590.80 seconds, implying 61.65% avoided. Long tasks dominate this ratio of sums. It excludes worker startup, recommendation, prediction and scoring. The separate [time prediction experiment](../results/training_time/README.md) measures how accurately fit time can be estimated before training.
