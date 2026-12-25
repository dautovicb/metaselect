# Expanded classification benchmark

All 96 additions have five recorded outcomes. The first Colab session covered
25 pairs and the second covered the remaining 455. We checked the 94 archived
holdouts against their frozen hashes and recomputed all 465 successful macro-F1
scores from the saved predictions. Two tasks stopped before split archival
because their training matrices exceeded the available memory.

| Collection | Tasks | Outcomes | Measured scores | Tasks with all five scores |
|---|---:|---:|---:|---:|
| [CC18](cc18-report.md) | 72 | 360 | 358 | 70 |
| [TabZilla additions](tabzilla/results.csv) | 96 | 480 | 465 | 90 |
| [Combined](../data/tabzilla/meta_dataset.csv) | 168 | 840 | 823 | 160 |

The combined table contains 145 families. The 160 tasks with complete
five-way comparisons span 137 families. Six other tasks have partial scores
and two have no scores. Failed attempts retain their status and blank targets.

## Incomplete additions

| Task | Missing scores | Recorded reason |
|---|---|---|
| Amazon employee access (34539) | Decision tree | Fit exceeded 30 minutes |
| Robert (168332) | XGBoost | Fit exceeded 30 minutes |
| Airlines (189354) | KNN | Prediction exceeded the pair's 30-minute budget |
| Dionis (189355) | Random Forest and XGBoost | Random Forest worker exited with signal 9 during fit. The cause is unconfirmed. XGBoost timed out during fit. |
| Albert (189356) | All five | Dense training matrix alone required 2.46 TiB |
| Click prediction (190408) | All five | Dense training matrix alone required 24.31 GiB |

The two original XGBoost timeouts on Devnagari-Script and CIFAR-10 remain
unchanged. The decision to skip an oversized training matrix applies to all
candidates because every pipeline uses dense float64 inputs.

## Base classifiers across the 160 complete tasks

Each task contributes equally. Every candidate tied for the highest macro-F1
gets a win, so the counts sum to more than 160.

| Classifier | Mean macro-F1 | Median macro-F1 | Wins including ties |
|---|---:|---:|---:|
| Random Forest | 0.7919 | 0.8505 | 56 |
| XGBoost | 0.7906 | 0.8459 | 67 |
| Decision tree | 0.7504 | 0.7899 | 21 |
| KNN | 0.7362 | 0.7826 | 21 |
| Logistic regression | 0.7334 | 0.7670 | 36 |

Random Forest had the highest mean and XGBoost won most often. These are
base classifier results. Evaluating recommenders requires holding out dataset
families and fitting each strategy on the remaining folds.

## Reproduction

Run `python -m src.meta_dataset reports/tabzilla --expanded` from the
repository root. The [addition metadata](tabzilla/metadata.json) and results
are the compact export of batch `4af55ec607f99027bb86`. The builder reads
the original [CC18 batch](cc18) separately. The compact export reproduces
the table without the raw predictions. Keep the full Drive batch for
[independent score verification](../tabzilla-collection.md#expanded-meta-dataset).
