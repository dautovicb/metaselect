# Does more training data help?

Run `python -m src.meta_evaluation.learning_curves` from the repository root.
Open **Recommenders → Does more training data help?** to compare all six training sizes.
The CSV files contain individual runs and means with sample standard deviations.

## Findings

| Fixed model | Training share | Top-1 | Top-3 | Mean regret ↓ | Macro winner recall |
|---|---:|---:|---:|---:|---:|
| XGBRanker + Fisher | 40% | 42.4% | 81.7% | 0.02481 | 23.5% |
| | 80% | 45.6% | 83.8% | 0.02265 | 25.6% |
| | 100% | 50.1% | 86.0% | 0.01949 | 27.7% |
| XGBRegressor + MI | 40% | 40.9% | 80.6% | 0.02222 | 21.6% |
| | 80% | 43.9% | 81.8% | 0.02076 | 22.9% |
| | 100% | 47.9% | 80.2% | 0.01690 | 25.7% |
| XGBRegressor + Fisher | 40% | 40.3% | 81.5% | 0.02404 | 21.3% |
| | 80% | 39.7% | 82.1% | 0.02490 | 20.6% |
| | 100% | 45.6% | 86.7% | 0.02324 | 24.3% |

The Fisher ranker's mean top-1 improved and regret fell at every step.
The MI regressor achieved the lowest full-size regret, although its top-3 coverage
fell by 1.6 percentage points from 80% to 100%. The Fisher regressor's regret
was almost identical at 60% and 100%. Its top-3 lead over Most Frequent remains
[uncertain](../fisher_tuning/README.md).

## Protocol

- Keep the five published family folds and fixed 100-round model settings.
  For each seed from 0 through 19, shuffle the sorted family IDs once.
  In each fold, exclude test families and take nested prefixes of 10%, 20%,
  40%, 60%, 80% and 100% of the eligible families, rounded to the nearest family.
  Refit preprocessing and the model on each training subset.
- Regressors use successful measurements including partial tasks (115–117
  training families per full fold). Ranking requires complete tasks (108–111).
  All three models share the same relative family order.
- Score the same 160 complete held-out tasks from 137 families at every size.
  Top-1 and top-3 count ties. Average these rates and macro-F1 regret within
  families first, then equally across families. For macro winner recall, pool
  unique winners across folds and average the five classifier recalls equally.
- Variation across seeds measures sensitivity to which families are included.
  At 100% the training sets coincide and variation is zero by construction.
  The bands do not quantify uncertainty on unseen families. These curves reuse
  the existing benchmark and cannot predict the gain from doubling its size.
