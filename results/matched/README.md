# Exact top-1 on the same holdouts

**Five-repeat validation selected 30 of 60 winners on 20 additional studies.** The target of 55% required 33. The three batches gave 10, 13 and 7 hits out of 20. Neither the target nor a consistent advantage over conservative validation was established. The dashboard keeps conservative validation as the default.

| Selector | Earlier 44 studies | Additional 20 studies | Additional studies, 60 distinct partitions |
|---|---:|---:|---:|
| Original ranker at `621f96d` | 41/132 (31.06%) | 17/60 (28.33%) | 17/60 (28.33%) |
| Conservative validation | 62/132 (46.97%) | 26/60 (43.33%) | 26/60 (43.33%) |
| Mean of three repeats | 64/132 (48.48%) | 28/60 (46.67%) | 28/60 (46.67%) |
| Mean of five repeats | 62/132 (46.97%) | 30/60 (50.00%) | 30/60 (50.00%) |

The columns on the right use the same 20 studies. Count those studies once. The earlier results are retrospective. The [additional design](PROTOCOL.md) and [sources](sources.csv) were fixed before fitting. The design refers to the local copy of the sources file as `panel.csv`. The original ranker used its own history and training descriptors on the same splits as the alternatives. The comparison measures the ranking step. Each method chose one classifier before assessment on the additional panel. Any exact maximum held-out macro-F1 counted, including ties.

## How reliable was the gain?

Across the additional studies the five-repeat mean gained six hits and lost two relative to conservative validation. The estimated gain was 6.67 percentage points with a paired 95% study bootstrap interval of −1.67 to +15.00 points. Its own interval was 38.33% to 61.67%. The final batch lost one hit relative to the default. The five-repeat method also gained 15 and lost 15 on the earlier studies.

The average macro-F1 shortfall from the best available classifier fell from 4.54 to 4.14 percentage points on the additional panel and from 2.23 to 1.89 on the earlier panel. Lower shortfall is useful but earns no extra credit toward exact top-1.

Only 5 of the 20 additional studies had even one classifier that won or tied on all three partitions. The median test partition contained 68 rows. The selected five-repeat models scored an average of 20.76 macro-F1 points higher on their own training rows than on the held-out rows. This gap concerns the fitted classifiers. It does not by itself establish selector leakage. Small tests, related data sources and poorly documented variables limit generalization.

## Safeguards and replication

Used 7,397 complete records for the fields in the additional manifest. Grouped normalized copies and supplied IDs, checked for exact target encodings in training and compared actual transformed training and assessment matrices at both model input precisions. No matching transformed rows were found. This cannot exclude every outcome proxy or shared source population.

Two partitions repeated under different seeds. The [replacement rule](distinct.md) was written from the hashes before reviewing the results. The sensitivity analysis replaces seed 137 with 138 for Ecdat_Journals and folio_verre. The third batch retains its original column name. See `actual_seed` for the seed used. Mean shortfall in this check was 4.52 points for conservative validation and 4.12 for the five-repeat mean.

Run `python results/matched/replay.py` from the project root with NumPy installed. It recomputes the three validation choices from all 25 saved validation scores per split, checks every method's recorded choice against the five held-out scores and verifies summary intervals. It uses 10,000 bootstrap draws with seed 81, resampling entire studies with all their repeats paired. Original and cross-study ranker predictions are saved inputs to this check. It does not refit models.

| Decisions and component scores | Estimates and intervals |
|---|---|
| [Earlier studies](previous.csv) | [Earlier summary](previous_summary.csv) |
| [Additional studies](additional.csv) | [Additional summary](additional_summary.csv) |
| [Distinct partitions](distinct.csv) | [Distinct summary](distinct_summary.csv) |

Local fitting scripts, source data, the archived ranker and decision hashes are under `/workspace/scratch/compare75`. The additional panel uses `fresh/experiment.py` for validation and assessment and `fresh/original.py` for the archived ranker. The earlier studies use `extra.py` to add the two five-fold repeats to existing validation records.
