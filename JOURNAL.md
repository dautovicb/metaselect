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

## Fresh validation on all 160 tasks

Started from clean commit `75de985` with the pinned packages on Python 3.12.14. The raw OpenML tables and source metadata were local. The 160 reconstructed partition hashes matched the recorded hashes. No archived validation scores were read. For each task the five classifiers were fitted on three training folds for seeds 17, 43 and 89, for 7,200 new fits. The conservative rule and classifier order were fixed in advance. The first check used the original published test winners, with exact ties receiving full credit.

| Inner validation on the original outer split | Correct first picks | Equal-family top-1 | Equal-family top-3 | Mean macro-F1 loss |
|---|---:|---:|---:|---:|
| Historical row folds | 106/160 | 68.0049% | 94.04% | 0.01262 |
| Group identical training profiles | 99/160 | 64.1119% | 94.77% | 0.01528 |

The unweighted historical hit rate is 66.25%. The reported 68.00% gives each of 137 dataset families one vote. A descriptive 95% interval from 10,000 whole-family bootstrap draws with seed 81 was 60.22–75.43%. This interval omits uncertainty from choosing the rule on historical data.

Grouping changed 19 picks. Only folds with repeated profiles in the sample needed refitting, adding 2,940 fits. All other folds used this run's identical new results. The table includes collins and cardiotocography, which the dashboard's target-code check would block. Excluding them leaves 97/158 grouped hits and 63.58% across 135 families. The grouped comparison holds the original outer test fixed. New uploads also group the outer split. No claim of generalization follows from reproducing the historical score.

## Branch improvements

Created `improve/validation-efficiency` directly from `75de985` in a separate local worktree. No decision rule, model parameters, seed or fold budget changed.

- Fit preprocessing twice per fold, once per scaling choice. This reduces preprocessing fits from 45 to 18 while keeping all 45 classifier fits. The label codes are local to each training fold, including folds missing a class.
- Identify duplicate profiles in blocks of 32 features. Once every row is distinct, further features cannot reconnect rows. IDs still join profiles transitively. This avoids copying the full wide matrix.
- Display how often the recommended classifier won or tied across the three training repeats. On historical row folds it won or tied all three times on 92 tasks, with 70 correct picks against the published winners. It was correct on 36 of the other 68. This count describes sensitivity to the splits. It does not calibrate a probability.

The branch matched all 45 individual macro-F1 values on credit-approval, tic-tac-toe and hill-valley bit for bit. Total single-thread process CPU time for those three validations was 32.12 s before and 31.28 s after in one paired run. This small timing difference may be noise. In separate processes grouping a seeded 6,000 × 1,200 numeric table, then a copy with every third row duplicated, both sequences of group IDs matched. Peak process memory across those two cases fell from 434 to 306 MiB. Benchmarks are local and machine-specific.

All 193 tests passed, including fold isolation, missing fold classes, wide profiles, repeated indices and the displayed tie count. Ruff and Git whitespace checks passed.

## Overlap audit and independent classifier refits

The original test partition shared at least one normalized predictor profile with training on 68 tasks, for a total of 52,517 test rows. The branch recovered the original number of distinct training profiles on all 160 tasks. Excluding the union of overlap and target-code flags left 91 tasks in 84 families. Both validation methods scored 55/91 and 60.91% family-weighted against the published winners. Different checks produced the earlier 50-task screened set. These subsets cannot validate performance on future uploads.

The supplementary comparison also trains each full classifier from raw data. At the first reporting checkpoint, all five were complete on 119 tasks. One winner had changed. On blood-transfusion-service-center, KNN rose from 0.66234 to 0.66847 macro-F1, overtaking XGBoost at 0.66460. The locked pick was KNN. No selection rule was changed.

Poker Hand's random forest exceeded available memory twice. Accumulating probabilities from five trees at a time completed all 100 trees in the original seed order. Three smaller datasets gave identical seeds, probabilities and labels to the standard forest. Six unrelated local TLC raw downloads were temporarily backed by disk with checksum verification to free memory. The background monitor restores the files on exit and updates the separate local report at `/workspace/scratch/refit160/STATUS.md`. The full run records individual class counts and compares exact rational macro-F1 winners with floating-point winners. The original 68.00% comparison uses published winners throughout.

## Experimental adaptive selection on fresh studies

Started from `af2c323` on the local improvement branch. The [protocol](results/adaptive/PROTOCOL.md) and the [24-study manifest](results/adaptive/panel.csv) specify the inputs, splits and decision criteria. Downloaded public records locally from the Rdatasets collection. Screened URLs against earlier project source manifests and chose predictors explicitly. Excluded fields such as the final reservation status when predicting a cancellation, course grades for exam prediction and area labels for olive region prediction. Removed rows without a target. Used normalized duplicate profiles for every inner and outer split, linking Galton families by ID as well.

Implemented two experimental options under Advanced settings. The first rechecks uncertain choices with five folds on up to twice the rows. The second uses a similarity-weighted historical ranking only for near ties and requires independent sources. Built the [history list](data/screened_history.csv) from prior overlap, target-code, entity, temporal and target-definition audits. Entire flagged families were removed, leaving 50 tasks from 46 OpenML families. No new study outcomes enter the history.

At 15:12 Sarajevo time the three recommendations on each of 72 splits were fixed, with SHA-256 hashes of every choice and initial score record written before the first assessment fit. The 14 focused tests passed. Code, data and results remain local.

### First assessment and post-fit audit

On 72 splits from 24 studies the original selector scored 31 hits, the five-fold recheck 29 and the historical tie-breaker 30. Exact ties received full credit. Rechecking changed 20 picks. Six changes gained a win and eight lost one. The recheck reduced mean loss from 0.02351 to 0.02136 macro-F1. The 95% paired study interval for its top-1 gain was −12.50 to +6.94 points. Only four studies had any one classifier that won or tied on every split.

The [audit](results/adaptive/original_audit.csv) repeated the selected model fits, checked the scores against the assessment records and compared model inputs after fitting transformations strictly on training rows. The hybrid's average training lead was 14.75 macro-F1 points. Agreement between training-only validation averages and mean test scores does not rule out selection errors or overfitting.

Matching raw profiles missed 637 test rows across seven splits where median imputation made inputs identical. The matches involved AirBnB, SLID and politicalInformation. They may include genuinely different people or listings. On the other 21 studies, exact hits were 28/63, 27/63 and 26/63. A source review also identified a possible relationship between the Galton study and previously examined Galton family data. Keeping that possible relative out of this sensitivity check gave 26, 25 and 24 hits in 60 trials. All 24 studies remain in the primary table. The screened OpenML prior contains none of these studies.

### Imputation safeguard

Group potential median matches before each split. For rows matching on the complete numeric and categorical inputs, coarsen the group only where at least one row has a missing numeric value. Retain exact profiles in unaffected groups and still link identities transitively. This uses no fitted medians, no outcomes and no validation scores. A highly incomplete table can have too few remaining groups for a safe split. Added tests for that case, transitive ID links and disjoint transformed inputs. Replay the five studies with incomplete numeric predictors on all three seeds, leaving the 19 unaffected studies unchanged. This is an audit of previously assessed studies.

### Independent bootstrap experiment

[Second design](results/adaptive/bootstrap_protocol.md) and [manifest](results/adaptive/bootstrap_panel.csv). On 20 separately sourced tasks, compare the baseline with the probability of winning on resampled groups of out-of-fold predictions. Every candidate gets the same 512 draws in each of three repeats. The method is run outside the application pending evidence. Use complete records for the stated predictors. Check the actual transformed train and test matrices for matches, with linked flock and address IDs where supplied.

### Results with the safeguard

[Report and per-study results](results/adaptive/README.md). Refit all 15 splits of the five studies with incomplete numeric inputs. The scaled and tree-input comparisons both fell from 637 matched test rows to zero across the 72 splits. The baseline picked 33 winners, the recheck 34 and the combined method 32. The recheck gained ten and lost nine. The paired 95% interval for its difference was −9.72 to +13.89 percentage points. Two tasks had more than 5,000 training rows, so the expanded row limit only affected four of the rechecked splits. A new confirmation panel would be needed for any benefit claim.

On 20 separate complete-record studies, grouped bootstrap wins gave 24/60 versus the baseline's 29/60. Both candidates in the app stay experimental and opt-in. Left conservative validation as the default, with the new imputation safeguard for all uploads. The 75% target remains unmet. Training gaps and unstable test winners remain substantial.

### Final checks

The first full test run had one Streamlit timeout while model workers were active. That test passed separately without changing its timeout. After the imputation fix, all 202 tests passed together in 395.57 seconds. Ruff and the Git whitespace check passed. A separate standard-library check confirmed the raw file and decision hashes, linked training and assessment records by split hash, and recomputed exact winners, hit totals and mean losses from the recorded scores.

The three local study folders and offline reproduction commands are listed in `/workspace/scratch/selector-study/README.md`. Verified the wrapper syntax and inputs for all three panels in separate Git archives. The training stages ran directly during the experiments. The combined wrapper was not run a second time end to end. The older 160-task historical classifier refits remain a separate job. After another memory interruption they resumed sequentially from 626 completed models. No results from that job entered these new comparisons.

## Matched original selector comparison and 55% target

Started from `fe07556`. Extracted local snapshot `621f96d` from origin/main without checking out or changing either main branch. Reconstructed all training descriptors from the raw tables and verified the same 132 outer partition hashes. Ran the original rank_algorithms with its own benchmark history. Both selectors were graded on the identical five scores per case. This isolates the ranking step. The original dashboard's own choice of outer rows would have made a different comparison.

| Study panel | Original Fisher ranker | Current conservative validation |
|---|---:|---:|
| 24 studies, guarded folds | 29/72 (40.28%) | 33/72 (45.83%) |
| 20 studies, complete records | 12/60 (20.00%) | 29/60 (48.33%) |
| Descriptive average across 44 studies | 41/132 (31.06%) | 62/132 (46.97%) |

The gain across the 44 studies was 15.91 percentage points, with a paired 95% study interval of +3.79 to +28.03 points from 10,000 draws at seed 81. This is a convenience sample with related domains. Generalization to arbitrary new studies remains uncertain.

Averaging the three initial repeats gave 64/132. A regularized logistic model predicted if a candidate would win using only classifier identity, validation margins, ranks and variability scaled by training size. Its cross-study predictions scored 63/132 with one entire study withheld at a time. Training on one panel and testing on the other also gave 63/132. No held-out study's own results were used for fitting that study. These are exploratory comparisons on previously examined sources.

[Additional study design](results/matched/PROTOCOL.md). Fixed the 20 additional tables and the five-repeat estimator before training. Compare both the three-repeat mean and two extra five-fold repeats against the original ranker and the default. The new selector gives all five repeats equal weight. It uses 95 training-only fits compared with 45 in the default. The retrospective comparison uses two new five-fold runs on the same 44 earlier studies. No holdout results determine the choice for any given split.

### Five-repeat results and release decision

[Matched report, recorded scores and replay](results/matched/README.md). Downloaded and checked 12 Rdatasets and eight PMLB tables. The 20 additional studies contained 7,397 complete records. Locked each decision and the original ranker's prediction before assessment. No matching transformed training and test rows were detected. Unknown proxies or relationships between studies remain possible.

The five-repeat mean achieved **30/60 (50%)** versus 26/60 for the default, 28/60 for the three-repeat mean and 17/60 for the original ranker. It needed 33/60 just to reach the point target. Its three batches were 50%, 65% and 35%. The paired gain over the default was +6.67 percentage points with a 95% interval from −1.67 to +15.00. Replacing two repeated partitions according to the predeclared hash check left every method's hit count unchanged. On the earlier 132 splits the extra 6,600 fits gave 62 hits, tying the default. Average macro-F1 shortfall improved on both panels.

Only five additional studies had a common winner across all three splits, even allowing ties. The selected classifiers had a mean training advantage of 20.76 macro-F1 points. The evidence does not support stable 55% or an absence of overfitting. Kept the conservative default and made the five-repeat method opt-in under Advanced settings. The dashboard reports 95 validation fits. Its repeat win counter still describes the first three repeats.

All 29 focused adaptive, validation and AutoML tests passed. Refit the California schools split at seed 41 through the updated validation code and reproduced all 25 component scores exactly. The offline replay verified validation choices, tied winners, losses and study intervals on the earlier, additional and distinct-partition tables. The full suite was not rerun for this change. All work remained local.

## Exact first choices on 36 further studies

The [stability study](results/stability/README.md) tested the three-repeat
mean, the existing selectors and two near-tie rules. Exploratory refits on
the earlier 44 studies gave slightly different scores on this Mac. The
archived comparison uses the original records throughout. The new
comparison uses a shared set of fresh fits for every selector.

Fixed the [design](results/stability/PROTOCOL.md) and sources in `275b139`.
Before evaluating any of the 540 final classifiers, saved the decisions
from 10,260 training fits. The paired rule picked 56/108 winners, the
default 58 and the three-repeat mean 59. None achieved stable 70%. Added
the mean as an opt-in choice at the same cost as the default. Kept the
two near-tie rules in the offline comparison.

A separate follow-up used `automl.prepare` with dashboard seed 42. The
mean picked 18/36 winners and the default 17/36. All 204 tests passed.
The offline replay reproduced the recorded choices. A clean refit of
CreditCard and MathPlacement matched every training and assessment score
on their six splits.
