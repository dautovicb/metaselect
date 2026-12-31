# Exact first-choice accuracy on additional studies

**Stable 75% exact top-1 was not reached.** Keep three-repeat conservative validation as the default. The five-fold recheck made one additional correct choice across 72 comparisons after the imputation safeguard. The data are consistent with both a reduction and an increase in accuracy.

## Same 24 studies, three outer splits per study

A hit requires the recommended classifier to have the highest actual test macro-F1 among the five full candidates. Exact ties count. Each seed column counts hits out of 24. Mean loss is the mean difference in macro-F1 between the best and selected classifiers. Lower is better.

| Selection with the imputation safeguard | Seed 41 | Seed 83 | Seed 137 | Total | Exact top-1 | 95% study interval | Mean loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conservative validation | 12 | 13 | 8 | 33/72 | 45.83% | 31.94–59.72% | 0.02342 |
| Five-fold recheck | 9 | 14 | 11 | 34/72 | 47.22% | 33.33–61.11% | 0.02025 |
| Recheck with historical preference | 7 | 15 | 10 | 32/72 | 44.44% | 31.94–56.94% | 0.02214 |

The recheck cost 650 additional fits on top of 3,240 initial validation fits. It ran on 48 of the 72 splits. It gained ten hits and lost nine. Its paired difference was +1.39 percentage points with a 95% study interval of −9.72 to +13.89 points. It won on all three splits on 5/24 studies, versus 3/24 for the default. Only five studies had any one classifier among the winners on all three splits. This describes split sensitivity. It does not impose a ceiling on a selector that can adapt its choice to the training data.

The tie-breaker considered past performance on 18 splits and changed seven recommendations. The [50 reference tasks](../../data/screened_history.csv) come from 46 OpenML families after removing flagged families. The reference pool never included the 24 test studies. The assessment set contains 38,757 labeled records, with the same studies reused across seeds. These public datasets are a convenience sample. A new download URL alone does not prove a new population. For example, Galton family data appeared elsewhere in the older research. Excluding Galton gives 31, 32 and 30 hits respectively over 69 splits.

[Study sources, targets and hashes](panel.csv) · [Fixed design](PROTOCOL.md) · [All guarded decisions](guarded.csv) · [Paired intervals](guarded_summary.csv) · [Assessment audit](guarded_audit.csv)

## What the audit changed

The [first assessment](original.csv) gave 31/72 hits for the baseline, 29/72 for the recheck and 30/72 for the combined method. The choices and their input scores had been hashed before test fitting. The subsequent [matrix audit](original_audit.csv) found 637 test rows across seven splits with a matching training vector after imputation. All seven splits came from three studies. Identical vectors need not represent the same person. They make generalization to unseen profiles harder to assess.

For a conservative sensitivity analysis, the split now links possible median matches using only unfitted input values. Every split of the five studies containing incomplete numeric predictors was refitted, including the two studies without observed collisions. The other 19 studies had unchanged data and folds. The replay found zero matches after preprocessing across all 72 outer splits in either tree or scaled inputs. This replay revisits known studies and cannot serve as independent confirmation. The new grouping can combine genuinely distinct records. The tests do not rule out unobserved identity links, proxies or time effects.

The recheck selected models with mean training macro-F1 of 0.7844 and mean assessment macro-F1 of 0.6496. The gap exceeded 0.10 on 32/72 splits. The corresponding mean gaps were 0.1292 for the default, 0.1348 for the recheck and 0.1503 for the hybrid. There is no basis for claiming an absence of overfitting.

## Separate 20-study comparison

On a second panel of 13,310 complete records, a bootstrap estimated how often a classifier would win on resampled groups of out-of-fold predictions. All three choices per study were fixed before assessment. The transformed input check passed on all 60 splits. Each seed column below has 20 studies.

| Selector | Seed 41 | Seed 83 | Seed 137 | Exact hits | Top-1 | Mean loss |
|---|---:|---:|---:|---:|---:|---:|
| Conservative validation | 8 | 9 | 12 | 29/60 | 48.33% | 0.02085 |
| Bootstrap wins | 8 | 7 | 9 | 24/60 | 40.00% | 0.03167 |

The bootstrap gained four hits and lost nine. Its paired interval for the difference was −21.67 to +5.00 points. It remains outside the dashboard. Neither panel was used to search thresholds. Both panels used 10,000 paired study resamples with seed 81, preserving each study's three splits together. Their populations and screening rules differ, so report them separately. The earlier historical OpenML rate of 68.00% is a different comparison.

[Second design](bootstrap_protocol.md) · [Sources and hashes](bootstrap_panel.csv) · [All decisions](bootstrap.csv) · [Summary](bootstrap_summary.csv)

## Verification

All 202 application tests passed. A separate check of the input hashes, locked recommendations, split identities and classifier scores reproduced the hit counts and mean losses in these tables. The machine-local runs and command wrapper are indexed in `/workspace/scratch/selector-study/README.md`. Each run used the pinned local environment. No raw study records are committed here.
