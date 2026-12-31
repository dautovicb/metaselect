# Minimal validation update

Started from a fresh clone of upstream `621f96d`. The original research checkout ends at `99474d4`. This copy keeps the dashboard, examples, benchmark, five classifier definitions and pinned dependencies. Only local commits were made.

## Selection

Keep **Estimate only** for the Fisher ranker. For **Rank and compare**, use training-only validation with three fixed repeats, discarding the most atypical repeat and taking the lower remaining scores. This rule improved historical and external exact top-1 over the fast ranker. It costs 45 validation fits. The experimental regularization and cutoff searches changed the competition and did not reliably improve selection, so they are excluded.

Group identical predictor profiles and a user-selected ID across both levels of splitting. Keep the ID out of predictors. Block exact target codes in training. MiniBooNE exceeded its 30-second dashboard test with greedy grouped stratification. Above 10,000 groups, shuffled group folds kept groups intact and brought the individual test down to about ten seconds.

## Verification

A hit means the first choice attained the highest held-out macro-F1, including exact ties. Mean loss is the macro-F1 difference between the best and selected classifiers. Weight OpenML families and external studies equally within each comparison.

| Evidence | Fast hits | Validated hits | Fast exact | Validated exact | Mean loss before → after |
|---|---:|---:|---:|---:|---:|
| Historical OpenML, 137 families | 79/160 | 106/160 | 50.12% | 68.00% | 0.01949 → 0.01262 |
| Screened OpenML subset, 46 families | 22/50 | 30/50 | 43.84% | 60.14% | 0.02030 → 0.01655 |
| UCI, 30 studies, three splits each | 35/90 | 42/90 | 38.89% | 46.67% | 0.04221 → 0.02991 |

Recomputed the historical Fisher ranking from held-out families. Replayed the validation rule using archived training-fold scores. All 320 recommendations matched. Separately refitted all 23 screened tasks with at most 1,600 training rows, 100 features and ten classes. All five scores on each task matched the prior implementation within 1e-12. The historical splits include known overlap. The screened subset is part of that benchmark. Neither replay estimates accuracy on arbitrary new uploads.

The UCI replay used the archived 90 training-score matrices. The rule won 14/30 on each split. The paired study bootstrap interval for the gain was −8.9 to +24.4 percentage points (10,000 resamples, seed 81). This leaves considerable uncertainty about the gain on new studies.

## Grouped comparison on the last ten studies

Recomputed both rankings from the same training rows on three split seeds per study. Verified the original split hashes. Saved the picks before loading the original five classifiers' held-out confusion matrices with their default prediction settings. No additional calibration or ranking labels entered either method. This is a retrospective comparison on previously examined studies.

| Result | Fast | Validated |
|---|---:|---:|
| Pooled exact top-1 | 7/30 (23.3%) | 18/30 (60.0%) |
| Exact hits by seed | 4, 2, 1 | 5, 7, 6 |
| Winner on both separate assessments | 4/30 | 13/30 |
| Won all six assessments | 1/10 | 2/10 |
| Mean held-out macro-F1 | 0.6911 | 0.7051 |
| Mean loss to best | 0.02244 | 0.00843 |

Validation gained 13 wins and lost two. The paired study bootstrap interval for the difference was +10.0 to +63.3 percentage points. These studies do not establish stable 90% generalization or rule out overfitting. Timing estimates omit validation cost. All research data and comparison scripts remain outside this application checkout.

## Checks

The isolated upstream snapshot passed all 185 tests. The final checkout passed all 191 tests, including six new tests covering the selection rule, sampling, grouped separation, target leakage and dashboard integration. All six also passed in a separate environment installed offline from the unchanged requirements. Ruff and the Git whitespace check passed on the changes.
