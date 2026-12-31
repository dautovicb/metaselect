# How often did the first choice win?

**Stable 70% exact top-1 was not reached.** On 36 additional studies, the
three-repeat mean picked a winner on 59 of 108 splits (54.63%). The default
picked 58 (53.70%). The three-repeat mean gained eight wins and lost seven.
Its paired 95% interval for the difference was −5.56 to +7.41 percentage
points. Its second seed lost two hits. The dashboard keeps the conservative
default and offers **Three-repeat mean** under Advanced settings for the
same 45 validation fits.

## Fresh assessment

Each seed has 36 test splits. A hit requires the maximum test macro-F1
among the five original classifiers, including exact ties. Loss is the
average difference from that maximum. A small difference still counts as
a miss. The [plan](PROTOCOL.md) required 26 hits per seed and a lower
95% study bootstrap endpoint of at least 70%.

| Rule | 41 | 83 | 137 | Hits | Exact top-1 | 95% interval | Loss | Mean validation fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Conservative | 21 | 21 | 16 | 58 | 53.70% | 41.67–65.74% | 0.01110 | 45 |
| Three-repeat mean | 22 | 19 | 18 | 59 | 54.63% | 41.67–67.59% | 0.01155 | 45 |
| Five-repeat mean | 21 | 19 | 17 | 57 | 52.78% | 39.81–65.74% | 0.01165 | 95 |
| Three-repeat mean with near ties | 19 | 20 | 15 | 54 | 50.00% | 39.79–61.11% | 0.01345 | 45 |
| Paired recheck | 20 | 19 | 17 | 56 | 51.85% | 39.81–63.89% | 0.01323 | 65.37 |

The planned paired rule would have stopped after 45 fits on 64 splits.
The full experiment computed all 95 fits on each split to assess the
five-repeat comparator. Both near-tie rules performed worse than the
default here and remain in the replay script.

Twelve of 36 studies had a common winning classifier on all three splits.
The three-repeat mean chose a winner on all three splits for 11 studies,
compared with ten for the default. Splits from the same study share rows.
The intervals resample entire studies together.

## Previously examined studies

| Rule | Earlier 44 studies | Further 20 studies, distinct partitions |
|---|---:|---:|
| Conservative | 62/132 | 26/60 |
| Three-repeat mean | 64/132 | 28/60 |
| Five-repeat mean | 62/132 | 30/60 |
| Three-repeat mean with near ties | 67/132 | 30/60 |
| Paired recheck | 67/132 | 29/60 |

These figures use [archived scores](../matched/README.md). The earlier
44 studies informed the new rules, so their gains are exploratory. Across
all 100 studies, the three-repeat mean got 151/300 and the default got
146/300. This pooled count describes the three panels together.

## Supplementary checks

Using the [dashboard split](dashboard.csv) at seed 42 on the same 36 studies,
the mean chose a winner on 18 studies and the default on 17. None of the
partitions matched the three planned splits for that study. This was a
follow-up check on the same sources. It stays separate from the 108 results.

The first **two** recommendations included a winner on 87/108 fresh splits
(80.56%) for the mean and 81/108 (75.00%) for the default. On the earlier
panels the mean covered 95/132 and 41/60, compared with 90/132 and 43/60
for the default. This exploratory measure gives two chances to include a
winner and earns no credit toward exact first-choice accuracy.

## Performance follow-up

We refit the initial three repeats on the same 36 studies after changing how
rare duplicates are split. The first comparison fixes the original test rows
and reuses their measured scores. Six default picks changed, with the same
total hits. The mean macro-F1 gap to the winner rose from 0.01110 to 0.01248.

| Test rows | Default hits by seed | Default total | Three-repeat mean hits by seed | Mean total |
|---|---|---:|---|---:|
| Original run | 21, 21, 16 | 58/108 | 22, 19, 18 | 59/108 |
| Fixed after changes | 21, 20, 17 | 58/108 | 22, 19, 17 | 58/108 |
| New splitter throughout | 18, 23, 18 | 59/108 | 19, 22, 20 | 61/108 |

The new splitter changed 33 of the 108 test sets. We refit all five assessment
models on each changed partition. Those totals cannot establish an accuracy
gain on identical data. The separate seed 42 check stayed at 17/36 for the
default and 18/36 for the mean in both comparisons. These studies contain
complete records, so they do not measure the effect on incomplete uploads.

[Changed scores](performance.csv) record updated validation scores on the
original partitions (`frozen`) and results for changed partitions (`live`).
The replay applies both updates in order, keyed by study and seed.

### Local timing

On an Apple M1, these medians cover preparation through ranking with the
history table loaded. They exclude rendering and the five final model fits.
Each median uses three runs, with the worker pool running for the new
validation timings. The first 9,000-row run took 6.41 s before and 4.82 s
after, including worker startup.

| Input and action | Before | After |
|---|---:|---:|
| 9,000 rows, six numeric predictors, validated ranking | 6.15 s | 3.10 s |
| Same table with one duplicate, fast estimate | 1.36 s | 0.16 s |
| Titanic, validated ranking | 3.42 s | 2.06 s |

The numeric example used NumPy seed 41, standard normal predictors and
the sign of the first two predictors plus standard normal noise as the
target. The 15 validation scores matched exactly. On Titanic the updated
missing-value grouping gave 1,030 groups instead of 843. The default pick
changed from random forest to logistic regression on the new partition.
Keeping the old training rows reproduced the original scores exactly.

## Checks and reproduction

The [manifest](sources.csv) gives each source, checksum, target, predictors
and grouping field. The new panel had 137,813 complete records. All 108
partitions were distinct. An audit of the fitted scaled and tree inputs
found zero matching rows across training and assessment. Related
populations and indirect outcome proxies remain possible.

All decisions were saved before the assessment fits. The first 36 columns
of [fresh.csv](fresh.csv), including the header and line endings, have
SHA-256 `07f69c22ef03a3b27caf0d464afc373a17ee1daa3c5400fb0454879d76dc3344`.
The last five columns contain the held-out macro-F1 scores.

From the project root, run `python -m results.stability.replay` for the
offline comparison. To reproduce the original training splits, use commit
`0a86af1`. To train with the current splitter, run
`python -m results.stability.refit data/cache/stability` with a new output
directory. It downloads the public source files, verifies checksums and
saves decisions before scoring. The recorded run used Python 3.13.9 on
Apple silicon and the pinned packages. Results can vary across platforms.
