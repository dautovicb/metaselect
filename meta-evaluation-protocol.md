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

The original CC18 collection has the following assignments.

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

The three baselines and XGBRanker train on complete splits. XGBRegressor trains on
each successful candidate, including those on incomplete splits. All five
methods use the same complete splits for recommendation metrics.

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

Duplicate results, unknown algorithms and inconsistent dataset identities
are rejected. Custom CC18 inputs must contain a single benchmark batch.
The expanded scope accepts the two batches validated by the
[expanded importer](tabzilla-collection.md#expanded-meta-dataset). The CLI
rebuilds the table in memory from both compact exports and requires an exact
match with the saved CSV before fitting. It records both batch IDs in
`settings.json` and removes that provenance column from the evaluation input.

Exclusions are recorded in `exclusions.csv`, while `coverage.csv`
reports complete and excluded splits per fold.

Evaluation is skipped if any test fold has no complete splits.

## 4. Preprocessing

Each split has 14 meta-features and up to five observed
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

## 7. Recommendation strategies

Each method uses the same saved folds. The evaluator
creates a fresh estimator for each fold.

| Method | How it ranks candidates |
|---|---|
| Single Best Algorithm (`single_best`) | A mean DummyRegressor estimates each candidate's average macro-F1 on training splits. The highest mean wins. |
| Most frequent winner (`most_frequent`) | A DummyClassifier with `strategy="prior"` ranks by training win frequency. Its first choice is the most frequent winner. |
| Random Forest (`random_forest`) | A RandomForestClassifier with 100 trees and seed 42 ranks by predicted winner probability from the 14 training meta-features. |
| XGBoost regression (`xgb_regressor`) | One XGBRegressor predicts macro-F1 for each candidate on the held-out dataset. The highest prediction wins. |
| Pairwise ranking (`xgb_ranker`) | XGBRanker learns which candidate should rank higher within a split. The highest relative score wins. |

For both classifiers, each training split contributes one label. If several
candidates tie for the highest observed macro-F1, the first in benchmark
order supplies the label. The order is logistic regression, KNN, decision
tree, Random Forest, then XGBoost. The same order breaks ties in mean
scores, win counts and predicted probabilities. Candidates with no training
wins receive zero probability and retain their place in the candidate set.

On held-out splits, **Top-1 is winner accuracy** and accepts any tied winner.
The Virtual Best Algorithm is the highest observed macro-F1 on that split
(`best_macro_f1`). It provides the reference for regret and never makes a
recommendation. Single Best and XGBRegressor predict macro-F1. The
classifiers and XGBRanker leave MAE and RMSE blank.

### How XGBoost scores candidates

The [regression evaluator](src/meta_evaluation/regression.py) keeps one row
per dataset split and algorithm. The target is the measured macro-F1.
It appends five one-hot indicators to the 14 preprocessed features in the
benchmark order above. For example, KNN adds `[0, 1, 0, 0, 0]`. These 19
inputs let a single model share information across algorithms and learn
interactions with dataset characteristics. Missing results reuse the
split's features for prediction and have blank observed scores.

The squared-error objective targets continuous scores and penalizes large
misses. Depth 3 limits tree complexity given the small number of independent
datasets. A learning rate of 0.05 spreads updates over 100 trees. We fixed
these choices before evaluation without tuning on held-out folds. Histogram
splits, one worker and seed 42 keep the implementation reproducible.
Scores are ranked directly without rounding or clipping.

### How XGBRanker learns preferences

The [ranker](src/meta_evaluation/ranking.py) uses the same 14 features,
five algorithm indicators, tree settings and seed as XGBRegressor.
The [shared evaluator](src/meta_evaluation/candidates.py) fits preprocessing
and a fresh model on each training partition.

Each complete `(task_id, split_id)` forms one ranking query. Its five
candidate rows stay together in benchmark order. The evaluator passes
their group sizes to XGBRanker so the model only compares algorithms
within the same split. The separate `dataset_group_id` keeps related
tasks in the same cross-validation fold. Neither identifier is a feature.

We use `rank:pairwise` to learn preferences directly from observed macro-F1
without choosing relevance bins. Five candidates provide up to ten distinct
pairs. Equal observed scores give no preference. A narrow win and a large
win both establish the same ordering, so the objective does not directly
minimize regret. At prediction time, sort scores from highest to lowest,
breaking ties in benchmark order. Scores can be negative and only have
meaning relative to other candidates in the same query.

## 8. Pilot and full CC18 benchmark results

The [pilot](reports/meta-evaluation/pilot/summary.csv) checks the evaluation
procedure on 10 tasks across six groups with 50 successful candidate results.
It has its own grouped fold assignments. XGBRegressor achieved 0.0173
group-weighted regret and 0.2000 Top-1. Across the 50 scores its MAE was
0.3279 and RMSE was 0.3451. XGBRanker led the pilot with 0.0091
group-weighted regret and 0.5333 Top-1. The pilot and full runs use different test sets,
so their difference does not isolate the effect of training size.

The [full benchmark](reports/cc18-report.md) contains 360 candidate
results across 72 tasks in 59 groups. XGBoost timed out on Devnagari-Script
(task 167121) and CIFAR-10 (task 167124). The comparison
therefore covers 70 complete tasks in 57 groups.

Each baseline and XGBRanker train on 56 tasks and test on 14 per fold.
For the ranker, that means 280 training rows in 56 queries and 70 test
rows in 14 queries. No dataset group crosses a fold boundary.

The [baseline evaluator](src/meta_evaluation/__init__.py) groups the 350 eligible
candidate rows by `task_id` and `split_id`. It checks that the five rows
agree on all 14 features and pivots their scores into five columns. This
gives 70 feature rows and 70 matching score rows.

For fold 1, the evaluator trains on folds 2–5 and saves predictions only
for fold 1. Repeating this for all five folds gives each task one held-out
prediction per method, or 350 rows in `per_split.csv`. Single Best chooses
one algorithm per training set. XGBoost had the highest training mean in
all five full folds. In the pilot, Logistic Regression led in fold 5.

| Weighting | Method | Mean regret ↓ | Top-1 | Top-3 | NDCG@5 | MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Group | Single Best | 0.0109 | 0.3889 | 0.7749 | 0.9938 | 0.1472 | 0.1789 |
| Group | Most frequent | 0.0143 | 0.3450 | 0.9386 | 0.9931 | — | — |
| Group | Random Forest | 0.0239 | 0.4035 | 0.8070 | 0.9895 | — | — |
| Group | XGBRegressor | 0.0130 | 0.4064 | 0.8450 | 0.9942 | 0.1553 | 0.2056 |
| Group | XGBRanker | 0.0168 | 0.3801 | 0.8158 | 0.9929 | — | — |
| Task | Single Best | 0.0121 | 0.3857 | 0.7571 | 0.9935 | 0.1452 | 0.1739 |
| Task | Most frequent | 0.0165 | 0.3000 | 0.9143 | 0.9928 | — | — |
| Task | Random Forest | 0.0227 | 0.3857 | 0.8000 | 0.9899 | — | — |
| Task | XGBRegressor | 0.0143 | 0.4000 | 0.8143 | 0.9937 | 0.1482 | 0.1952 |
| Task | XGBRanker | 0.0170 | 0.3714 | 0.8143 | 0.9928 | — | — |

Single Best achieved the lowest mean regret under both weightings.
XGBRegressor had the highest Top-1 and NDCG under both weightings.
Its first choice cost 0.0021 more macro-F1 on average than Single Best
with equal group weights. Picking the winner more frequently can still
lead to greater losses on the remaining tasks.

The [full rankings](reports/meta-evaluation/full/rankings.csv) show that
XGBRanker recommended XGBoost 43 times, Random Forest 26 times and
Logistic Regression once. Its largest loss came on task 3022. It ranked
Logistic Regression first (0.7724 observed macro-F1) and the winner,
Random Forest, third (0.9595). This counted as a Top-3 hit and incurred
0.1871 regret. On the full benchmark the ranker trailed XGBRegressor on
all four group-weighted metrics. The two models also differ in training
coverage, since only the regressor uses the eight partial measurements.

### Score prediction on all tasks

The regressor predicts all 360 candidates across 72 tasks in 59 groups.
Folds 1 and 2 each hold out 75 candidates, including one timeout, and
train on 284 successful rows. Folds 3–5 each hold out 70 candidates and
train on 288 successful rows. Every row is held out once.

The [pooled errors](reports/meta-evaluation/full/score_errors.csv) cover
358 measurements, including eight from the two incomplete tasks. MAE was
0.1519 and RMSE was 0.2011. The two timeouts contribute neither training
targets nor errors. For example, on CIFAR-10 the regressor ranked XGBoost
first, but its benchmark run timed out, so regret is unknown. The table
above restricts even the error columns to complete comparisons.

See the [summary](reports/meta-evaluation/full/summary.csv) and
[per-split results](reports/meta-evaluation/full/per_split.csv).

### Expanded benchmark

The [expanded evaluation](reports/meta-evaluation/expanded/README.md) uses
the same estimators, hyperparameters, features and metrics with the
[combined family map](data/tabzilla/benchmark_inventory.csv). It generates
a separate [fold plan](reports/meta-evaluation/expanded/folds.csv) for all
168 tasks. See [coverage](reports/meta-evaluation/expanded/coverage.csv)
for the complete and excluded counts by fold.

## 9. Usage and reproducibility

Run the following commands from the repository root.

**Expanded CC18 and TabZilla benchmark**

```bash
python -m src.meta_evaluation --expanded
```

**Full CC18 benchmark**

```bash
python -m src.meta_evaluation
```

**Pilot evaluation**

```bash
python -m src.meta_evaluation --pilot
```

**Custom CC18 meta-dataset**

```bash
python -m src.meta_evaluation --table data/processed/meta_dataset_full.csv
```

The `evaluate()` function accepts a fold plan, a prepared meta-dataset
and a model factory. Models must implement `fit()` and `predict()`
and return five values per split.

Ranking-only methods use `predict_scores=False`, with higher values
indicating stronger recommendations.

### Output files

Reports are stored under `reports/meta-evaluation/` in separate `full/`,
`pilot/` and `expanded/` directories.

| File | Contents |
|---|---|
| folds.csv | Fold assignments |
| coverage.csv | Complete and excluded splits |
| exclusions.csv | Excluded candidates and reasons |
| rankings.csv | XGBRanker relative scores, ranks, recommendation and observed macro-F1 for complete splits |
| predictions.csv | XGBRegressor predictions, ranks, recommendation and available macro-F1 per candidate |
| score_errors.csv | Pooled XGBRegressor MAE, RMSE and measured and excluded candidate counts |
| per_split.csv | One recommendation and its metrics per method and held-out split |
| summary.csv | Group and task averages per method |
| settings.json | Candidate order, feature list, scikit-learn and XGBoost versions, model parameters and seeds |

The CLI validates saved folds against the inventory and creates them if missing.
Custom tables use the same output directory as the selected scope.
Each validated run clears previous metrics before writing new coverage.
If any fold has no complete splits, the run skips evaluation and leaves
only the fold assignments, coverage and exclusions.

## 10. Testing

```bash
python -m pytest tests/test_meta_evaluation.py -v
```

Tests cover fold reproducibility, group isolation, training-only
preprocessing, ranking query boundaries, incomplete results, ties, hand-calculated metrics,
result aggregation and cross-validation with known outcomes,
missing winner classes, unchanged recommendations after held-out score
changes and removal of stale metrics after a skipped run.
