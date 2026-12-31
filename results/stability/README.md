# Validation on 108 splits

Each of 36 [studies](sources.csv) used seeds 41, 83 and 137. A pick counts as correct when it has the highest held-out macro-F1 among the five classifiers, including exact ties. Both rules use the same 45 validation fits.

| Assessment | Conservative | Three-repeat mean |
|---|---:|---:|
| Before the performance changes | 58/108 | 59/108 |
| Same test rows after the changes | 58/108 | 58/108 |
| Current splitter throughout | 59/108 | 61/108 |

On fixed test rows, six conservative picks changed and the mean gap to the best macro-F1 rose from 0.01110 to 0.01248. The current splitter changed 33 test sets, so the last row cannot establish a gain on identical data. These studies use complete records.

Run `python -m results.stability.replay` to check [original scores](fresh.csv) and [updates](performance.csv) offline. The replay applies updated training scores to the original partitions (`frozen`), then replaces changed partitions (`live`).

Run `python -m results.stability.refit data/cache/stability` with a new output directory to repeat the current comparison. It verifies source checksums and saves the recommendations before fitting the assessment models.
