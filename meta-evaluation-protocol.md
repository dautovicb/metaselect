# Meta-evaluation protocol

## 1. Purpose

The goal is to evaluate how well MetaSelect recommends classification
algorithms for previously unseen datasets.

All recommendation methods use the same folds, evaluation rules
and metrics to ensure a fair comparison.

## 2. Grouped cross-validation

The evaluation uses five-fold cross-validation based on
`dataset_group_id`, defined in the [benchmark audit](benchmark-audit.md).

All results belonging to the same dataset and related datasets
are kept in the same fold to prevent data leakage.

Each fold is used once for testing, while the remaining four
folds are used for training.

### Fold assignment

- Sort dataset groups by decreasing size.
- Resolve equal group sizes by group ID.
- Assign each group to the fold with the fewest splits.
- If multiple folds have the same size, select the lowest fold number.

The assignment is deterministic and independent of algorithm scores.
The number of distinct groups must be at least equal to the requested
number of folds.

| Fold | Tasks | Groups |
|---|---:|---:|
| 1 | 15 | 10 |
| 2 | 15 | 10 |
| 3 | 14 | 13 |
| 4 | 14 | 13 |
| 5 | 14 | 13 |
| Total | 72 | 59 |

No group appears in multiple folds. Assignments are saved in
`folds.csv` for reproducibility.

## 3. Candidate eligibility

Only splits with five successful candidates are included in
training and evaluation.

Each candidate must have an `ok` status and a valid macro-F1
score between 0 and 1.

| Reason | Description |
|---|---|
| timeout | Execution time limit exceeded |
| memory_limit | Available memory exceeded |
| invalid_input | Invalid input data or partition |
| error | Candidate execution failed |
| missing_result | Candidate result is missing |
| missing_score | Macro-F1 score is missing |
| invalid_score | Invalid macro-F1 value |
| missing_status | Execution status is missing |

Failed and missing scores are never replaced with zero.

Duplicate results, unknown algorithms, mixed batches and
inconsistent dataset identities are rejected.

Exclusions are recorded in `exclusions.csv`, while `coverage.csv`
reports complete and excluded splits per fold.

Evaluation is skipped if any test fold has no complete splits.

## 4. Preprocessing

Each split is represented by 14 meta-features and five observed
macro-F1 scores in the candidate order defined in the
[benchmark protocol](benchmark-protocol.md).

The following preprocessing steps are applied within each iteration:

- Replace infinite feature values with missing values.
- Fill missing values using training medians.
- Use zero for entirely missing training features.
- Standardize features using training means and standard deviations.

Preprocessing is fitted only on the training folds and applied
to the test fold using the learned parameters.

A new model and preprocessing pipeline are created for each fold.
Identifiers, observed scores and execution details are excluded
from the input features.

## 5. Evaluation metrics

### Mean regret

Mean regret is the primary evaluation metric.

Regret = Best observed score - Recommended algorithm's observed score

For example, if the best algorithm scores 0.95 and the recommended
algorithm scores 0.93, the regret is 0.02.

Lower regret indicates better recommendations.

### Ranking metrics

| Metric | Description |
|---|---|
| Top-1 | Proportion of splits where a winner is ranked first |
| Top-3 | Proportion of splits where a winner is among the first three |
| NDCG@5 | Quality of the complete ranking of five candidates |

NDCG uses observed macro-F1 scores as relevance values and gives
more weight to higher-ranked candidates.

$$
DCG@5 = \sum_{i=1}^{5} \frac{rel_i}{\log_2(i+1)}
$$

$$
NDCG@5 = \frac{DCG@5}{IDCG@5}
$$

IDCG represents the ideal ranking. If all observed scores are zero,
NDCG is defined as 1.

### Prediction errors

MAE and RMSE are calculated only for methods that predict
performance scores.

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

Here, n is the number of candidates, $y_i$ is the observed score
and $\hat{y}_i$ is the predicted score.

### Handling ties

- All candidates sharing the highest observed score are valid winners.
- Recommending any winner produces zero regret.
- Top-1 and Top-3 accept any observed winner.
- Equal predictions are resolved using the original candidate order.
- All calculations use unrounded scores.

## 6. Result aggregation

Two aggregation methods are reported:

- **Task-level:** Average splits within each task, then average
  all tasks equally.
- **Group-level:** Average task results within each group, then
  average all groups equally.

Group-level mean regret is the primary result because it gives
equal importance to each dataset family.

For RMSE, squared errors are averaged before taking the final
square root.

## 7. Pilot evaluation

A DummyRegressor is used as a baseline. It predicts each algorithm's
mean macro-F1 score from the training folds.

The pilot includes 10 tasks across six groups, with 50 successful
candidate results and no exclusions.

| Metric | Group-level | Task-level |
|---|---:|---:|
| Mean regret | 0.0385 | 0.0328 |
| Top-1 | 0.3667 | 0.3000 |
| Top-3 | 0.4000 | 0.4000 |
| NDCG@5 | 0.9893 | 0.9900 |
| MAE | 0.1909 | 0.1538 |
| RMSE | 0.2153 | 0.1822 |

The pilot uses separate grouped fold assignments.

## 8. Full benchmark evaluation

The [full benchmark](reports/cc18-report.md) contains 360 candidate
results across 72 tasks in 59 groups. XGBoost timed out on Devnagari-Script
(task 167121) and CIFAR-10 (task 167124). Both tasks are excluded from
training and evaluation, leaving 70 complete tasks in 57 groups.

Each fold trains the same DummyRegressor baseline on 56 tasks and
tests it on 14. No dataset group crosses a fold boundary.

| Metric | Group-level | Task-level |
|---|---:|---:|
| Mean regret | 0.0109 | 0.0121 |
| Top-1 | 0.3889 | 0.3857 |
| Top-3 | 0.7749 | 0.7571 |
| NDCG@5 | 0.9938 | 0.9935 |
| MAE | 0.1472 | 0.1452 |
| RMSE | 0.1789 | 0.1739 |

See the [summary](reports/meta-evaluation/full/summary.csv) and
[per-split results](reports/meta-evaluation/full/per_split.csv).

## 9. Usage and reproducibility

Run the following commands from the repository root.

**Full benchmark**

```bash
python -m src.meta_evaluation
```

**Pilot evaluation**

```bash
python -m src.meta_evaluation --pilot
```

**Custom meta-dataset**

```bash
python -m src.meta_evaluation --table data/processed/meta_dataset_full.csv
```

The `evaluate()` function accepts a fold plan, a prepared meta-dataset
and a model factory. Models must implement `fit()` and `predict()`
and return five values per split.

Ranking-only methods use `predict_scores=False`, with higher values
indicating stronger recommendations.

### Output files

Reports are stored in `reports/meta-evaluation/full/` and
`reports/meta-evaluation/pilot/`.

| File | Contents |
|---|---|
| folds.csv | Fold assignments |
| coverage.csv | Complete and excluded splits |
| exclusions.csv | Excluded candidates and reasons |
| per_split.csv | Individual recommendations and metrics |
| summary.csv | Aggregated evaluation metrics |

Custom tables use the same output directory as the selected scope.
Each validated run clears previous metrics before writing new coverage.
If any fold has no complete splits, the run skips evaluation and leaves
only the fold assignments, coverage and exclusions.

## 10. Testing

```bash
python -m pytest tests/test_meta_evaluation.py -v
```

Tests cover fold reproducibility, group isolation, training-only
preprocessing, incomplete results, ties, hand-calculated metrics,
result aggregation and cross-validation with known outcomes,
and removal of stale metrics after a skipped run.
