# TabZilla collection and CC18 baseline

Issue [#22](https://github.com/dautovicb/metaselect/issues/22) expands the available
classification tasks. The new collection lives in [data/tabzilla](data/tabzilla).
The [expanded benchmark](reports/tabzilla-report.md) adds the new classifier scores.
The original recommendation folds, predictions and scores still describe CC18.
A successful collection means we can split a dataset and extract features. Only
a later benchmark can tell us whether all five classifiers finish.

## Collection outcome

| Step | Tasks |
|---|---:|
| Pinned TabZilla import IDs | 195 |
| Regression tasks outside scope | 19 |
| Classification pool | 176 |
| CC18 tasks reused unchanged | 72 |
| Additional classification tasks attempted | 104 |
| Repeated problems removed | 6 |
| Failed training class coverage | 2 |
| New tasks retained | 96 |
| **Total retained** | **168** |

The retained tasks span **145 dataset groups**, with 90 binary and 78
multiclass tasks. Training data contains missing values on 29 tasks.
All 168 partitions passed the coverage and disjointness checks. Of these,
166 are stratified. Solar Flare (2068) and fl2000 (3566) used the original
unstratified fallback and retained every class in training. The only feature
declaration warning was the existing numeric ratio discrepancy on Sick (3021).
We kept its original features and split. The numbers here describe collection
coverage, which includes the two tasks with prior XGBoost timeouts.

## Frozen CC18 results

The baseline is [commit 022a8b2](https://github.com/dautovicb/metaselect/tree/022a8b220c5a2839875ff24342840f8f40d243f6).
It includes the [72 original holdouts](data/processed/splits),
[360 benchmark outcomes](data/processed/meta_dataset.csv) and both sets of
[meta-evaluation reports](reports/meta-evaluation). XGBoost timed out on tasks
167121 and 167124. All five recommendation methods were compared on the same
70 complete tasks in 57 families. Each task was held out once across five folds.
The pilot used 10 tasks from six families with its own folds.

Each entry below averages within families and then weights each family equally.
Lower regret means less macro F1 lost compared with choosing the best candidate
on each task. Higher top-1, top-3 and NDCG are better.

| Method | Pilot regret | Pilot top-1 | Full regret | Full top-1 | Full top-3 | Full NDCG |
|---|---:|---:|---:|---:|---:|---:|
| Single best | 0.0385 | 36.67% | 0.0109 | 38.89% | 77.49% | 0.9938 |
| Most frequent | 0.0478 | 16.67% | 0.0143 | 34.50% | 93.86% | 0.9931 |
| Random Forest | 0.0437 | 16.67% | 0.0239 | 40.35% | 80.70% | 0.9895 |
| XGBRegressor | 0.0173 | 20.00% | 0.0130 | 40.64% | 84.50% | 0.9942 |
| XGBRanker | 0.0091 | 53.33% | 0.0168 | 38.01% | 81.58% | 0.9929 |

See the [pilot](reports/meta-evaluation/pilot/summary.csv) and
[full](reports/meta-evaluation/full/summary.csv) summaries for both weightings
and the [protocol](meta-evaluation-protocol.md) for metric definitions.
The pilot and full test populations differ. To measure the effect of additional
training data, hold the original CC18 test folds fixed and exclude every new
relative of a test task using the expanded group map. Refit even the baselines
on each training set. Keep expanded reports in a separate directory.

## Source and selection

We pinned [TabZilla revision dd2f32c](https://github.com/naszilla/tabzilla/tree/dd2f32cee8c404b30f61efa55577572c6680ab99/TabZilla).
To reconstruct [source.csv](data/tabzilla/source.csv), take the union of the
194 IDs in `openml_easy_import_list.txt` and task 3021 from
`tabzilla_preprocessors_openml.py`. Sort by numeric task ID, look up the OpenML
task type and record the dataset ID for classification tasks. The 19 regression
tasks are listed for traceability. The resulting 176 classification IDs also
match the intersection of the import list including 3021 and the task IDs in
TabZilla's metafeatures CSV. We used the full classification pool because the
[paper](https://arxiv.org/abs/2305.02997) selected its 36 hardest problems
using model performance. No TabZilla scores, tuned settings or features enter
MetaSelect.

## Duplicate decisions

The [decision ledger](data/tabzilla/decisions.csv) accounts for every source ID.
Original CC18 tasks take priority, followed by new tasks in ascending ID order.
We check OpenML dataset IDs and nonempty source MD5 checksums. For new tasks
with a matching shape we also hash each labeled row, sort the hashes and compare
SHA-256 digests. This ignores row order and column names while preserving
multiplicity. Dtype changes, reordered features, recoding and subsets can
escape that check. Manual review identified these additional equivalents.

| Excluded task | Kept task | Evidence |
|---:|---:|---|
| 3952 | 2076 | Chess endgame, same 28,056 positions and depth target |
| 3953 | 7592 | [Adult training subset](https://www.openml.org/d/1119) of the 48,842-row version |
| 9987 | 9986 | [Same gas sensor measurements](https://www.openml.org/d/1477) with concentration added |
| 146192 | 146821 | Same 1,728 cars and four labels, one-hot versus six original fields |
| 146206 | 3954 | MAGIC telescope, same 19,020 events and two classes |
| 146818 | 29 | [Australian](https://www.openml.org/d/40981) imputes Credit Approval and drops a feature |

Related tasks with different prediction targets or distinct samples can still
provide information. The expanded [group map](src/datasets/groups.py) keeps
horse colic, UCI heart, Friedman, forest cover, MNIST digits, census income,
credit approval and Landsat relatives together in addition to the original five
CC18 families. Some links are precautionary, particularly anonymized challenge
data. Group IDs represent a provenance judgment, not proof of independence.
Guillermo and Riccardo have the same dimensions (20,000 × 4,296) but
different class proportions. A separate comparison found no matching predictor
row hashes after converting both matrices to float32 in their published column
order. Both are retained. This check cannot detect transformed inputs.

Use the expanded inventory for every task in a combined experiment, including
the 72 reused tasks. Joining the old and expanded inventories would count those
tasks twice and miss new family links.

## Reproduction

From the repository root with the project dependencies installed, run

```sh
python -m src.tabzilla
python -m pytest -q
```

The command uses the existing CC18 summaries, features and split files and
requests only the additional tasks for collection. Duplicate checks may read
original data through the shared OpenML cache. It uses the same seed 42
80/20 holdout, stratification fallback and 14 training-only features. Audiology
(7) and Primary Tumor (146032) lose a class from the training partition after
fallback. They are recorded in [failed_datasets.csv](data/tabzilla/failed_datasets.csv).
We never retry with a different seed to force acceptance.

OpenML's Parquet downloads for Helena, Riccardo and Albert lacked valid footers
during collection. The shared loader requests the original ARFF for these IDs
in both collection and benchmarking. Allow space for the OpenML cache and large
intermediate tables. Raw inputs remain local. Check each dataset's terms before
redistributing any data.

The initial build used Python 3.14.7 for the new tasks. The 72 reused records
come from the [original manifest](data/processed/run_metadata.json) under Python
3.13.9. Both runs used the same extraction schema, OpenML, pandas, NumPy and
scikit-learn versions. The local cache took about 4.7 GiB after collection,
and the expanded split JSON files occupied about 73 MiB.

The command stages outputs in a temporary directory. Download or extraction
failures abort publication. The tracked summaries, features and decision ledger
must match on rerun, including the SHA-256 of every split. The generated
`data/tabzilla/splits/` directory is local. The benchmark restores individual splits as needed.
The [run manifest](data/tabzilla/run_metadata.json) records the initial build,
including the new attempts, reused IDs and final retained IDs. The
[inventory](data/tabzilla/benchmark_inventory.csv) audits the retained tasks.
The original collection and evaluation commands continue to default to CC18.

## Benchmark readiness

**Check memory before benchmarking the expansion.** In particular, Albert
(task 189356) has 340,192 training rows. Counting unique training values after
the existing category token conversion gives 993,294 columns including numeric
predictors. A single dense float64 training matrix would require about 2.46 TiB
(340,192 × 993,294 × 8 bytes), before model overhead. The collection never
materializes this matrix. Inventory usability covers the data and partition
checks only. The [benchmark protocol](benchmark-protocol.md) now checks the
minimum dense training allocation during preparation. If it exceeds available
memory, each pending algorithm receives a `memory_limit` result at the
`memory_preflight` stage without a score. Other allocations can still exhaust
RAM. This does not change preprocessing or estimator settings.

The [Colab notebook](notebooks/benchmark_colab.ipynb) selects only the 96
additions. The batch uses the complete ledger of split hashes from the start.
For each pending task, the worker loads the cached or downloaded OpenML data
and uses saved positions when available. On a fresh checkout it reproduces the
seeded split from those rows. The serialized bytes must match the recorded
SHA-256 before the runner can fit any classifier. A mismatch yields
`invalid_input` at the split stage. After successful preparation the runner
archives the split under the batch so verification works after a runtime reset.
The score check validates the hash, row order and macro F1 for each success.

To smoke-test the runner on a small new task, use a separate output directory.

```sh
python -m src.benchmark --collection data/tabzilla --output data/benchmarks/tabzilla --task 59
```

Local smoke results stay outside the published CC18 baseline. For the full
Colab workflow and resumption instructions, see [Train on Colab](README.md#train-on-colab).

## Expanded meta-dataset

Issue [#28](https://github.com/dautovicb/metaselect/issues/28) joins the two
benchmark batches. Use the [import commands](README.md#build-the-expanded-meta-dataset)
in the checkout containing this builder. The import reads saved results and
never launches classifiers or changes the benchmark in Drive.

| Source | Task selection | Number of outcomes |
|---|---|---:|
| Frozen [CC18 batch](reports/cc18) | 72 reused | 360 |
| One TabZilla batch, possibly resumed across sessions | 96 added | 480 |
| Combined table | 168 distinct tasks, 145 families | 840 |

The verified export supplied 465 new scores. Combined with the 358 original
scores, this gives 823 training targets. A smoke test or partial snapshot can be inspected using
`--check-additions` but cannot create the expanded table. Missing results must
be completed in the original batch. Recorded timeouts, memory limits, invalid
inputs and other failures count toward coverage and retain blank targets.

### Import checks

- The builder checks the CC18 batch against its own saved input files. It
  reconstructs the expected TabZilla experiment from the #27 benchmark code,
  protocol, frozen ledger, split digests and the original benchmark package
  versions. Use the same runner revision as the Colab run. The importer may
  run under a different local Python version.
- The two batch IDs and protocol hashes differ because #27 added memory
  checks and split restoration. Candidate code, preprocessing, seeds, thread
  counts, timeouts and resolved settings must be compatible. New multiclass
  XGBoost configurations use each task's actual class count.
- Each added task needs exactly one outcome per candidate. Duplicate run IDs,
  reused or excluded tasks in the new batch and mismatched session or dataset
  identities stop the import. The original 72 tasks keep their measurements,
  split hashes and training features. All groups come from the expanded
  inventory, including the original tasks that now have relatives.
- With the full batch folder, the importer checks archived split hashes, row
  positions, labels and prediction identities and recomputes macro F1. A
  preparation failure can lack a split archive. If both artifact directories
  are absent, the importer explicitly reports that it checked only the two
  benchmark files against the frozen inputs. This supports compact exports
  after verification in Colab. Supplying only part of the required artifacts
  for a successful run fails validation.

The output preserves the existing column schema, both batch IDs and original
session and run IDs. Rows are sorted by task and benchmark algorithm order.
Only successful outcomes supply training targets. A complete five-way
comparison needs five successful runs on that task. The original single-batch
evaluation command still targets CC18. Run `python -m src.meta_evaluation --expanded` for the
[expanded evaluation](reports/meta-evaluation/expanded/README.md) with new grouped folds.
