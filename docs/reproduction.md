# Reproducing MetaSelect

Install the pinned [dependencies](../requirements.txt) using the [quick start](../README.md#quick-start). Run commands from the repository root with the virtual environment active. Use a clean working copy if you want to compare generated CSVs with the published results. Evaluation writes to tracked paths under `results/`. Feature extraction can also replace published data.

## Offline evaluation

The repository includes the measured [meta-dataset](../data/meta_dataset.csv), [family inventory](../data/benchmark_inventory.csv), [supervised features](../data/supervised_features.csv) and [landmark scores](../data/landmark_features.csv). No OpenML download or classifier training is needed to evaluate recommenders on these measurements.

```sh
python -m pytest -q
python -m src.meta_evaluation
python -m src.meta_evaluation.supervised
```

The baseline checks the [table checksum](../data/meta_dataset.sha256), assigns folds and writes held-out choices to [baseline](../results/baseline/). The supervised comparison uses the Most Frequent results from that run. Check the `xgb_regressor,information` row in [summary.csv](../results/supervised/summary.csv) for mean regret of 0.01690. The [evaluation protocol](evaluation-protocol.md) includes a separate check of the 61.65% fit-time calculation.

### Additional offline experiments

Run individual commands as needed. The linked reports describe model settings, outputs and interpretation.

| Command | Output |
|---|---|
| `python -m src.meta_evaluation.learning_curves` | [Training family subsets](../results/learning_curves/README.md) |
| `python -m src.meta_evaluation.ablation` | [Permutation and retraining comparisons](../results/ablation/README.md) |
| `python -m src.meta_evaluation.pairwise` | [Ten candidate pairs and 31 portfolios](../results/pairwise/README.md) |
| `python -m src.meta_evaluation.landmarking` | [Regression and voting with landmark scores](../results/landmarking/README.md) |
| `python -m src.meta_evaluation.training_time` | [Held-out runtime estimates](../results/training_time/README.md) |
| `python -m src.meta_evaluation.tuning --jobs 5` | [MI regression grid](../results/tuning/README.md) |
| `python -m src.meta_evaluation.tuning --ranker --jobs 5` | [Fisher ranking grid](../results/ranker_tuning/README.md) |
| `python -m src.meta_evaluation.tuning --fisher --jobs 5` | [Fisher regression grid and shortlists](../results/fisher_tuning/README.md) |

The grid searches are computationally expensive. Reduce `--jobs` to limit concurrent workers. Open **Recommenders** in the dashboard to inspect curves and winner recall. The [pilot and CC18 snapshots](../results/history/README.md) use historical populations and remain separate from these commands.

## Optional OpenML downloads

To rebuild supervised descriptors from original training rows and rerun the supervised comparison, use `python -m src.meta_evaluation.supervised --extract`. The extractor checks reconstructed partitions against the [split hashes](../data/splits.csv).

### Extract landmark features

Run from the project root. The first run may download datasets from OpenML. The command reuses `data/cache/openml` by default. Pass `--cache-dir PATH` to use an existing cache elsewhere.

```sh
python -m src.landmark_features
```

The extractor verifies each outer split against `data/splits.csv` and uses only the original training rows. It scores depth-one and depth-three decision trees (seed 42), one-nearest neighbor, Gaussian Naive Bayes, and linear discriminant analysis (default SVD solver). Each feature is the mean validation macro-F1 across three shared, shuffled stratified folds with seed 42. Imputation and encoding are fitted inside each fold, and only 1-NN scales numeric predictors.

The sample uses at most 2,000 rows. Above that cap, the sampler reserves three rows per class, then allocates the remaining slots proportionally to the remaining class sizes. This can give rare classes more representation than strictly proportional sampling. If the sample cannot include every class with at least three examples, all five scores are left blank. If a model fails one fold or exceeds the memory budget, its score is left blank and the other models can finish.

The command writes features to `data/landmark_features.csv` and timings and failure reasons to `data/landmark_diagnostics.json`. Rerun the same command to resume from `data/cache/landmark_checkpoint.json`. A blank score in the CSV belongs to a processed split. Splits that have yet to be processed have no row. Keep the checkpoint when moving or resuming a run, and run one extractor at a time.

```sh
python -m src.landmark_features --retry-failed
```

This retries tasks with any missing landmark scores. If a retry fails for a previously successful model, the extractor keeps its earlier score and records the new error under `retained_after_retry`. Timings describe the latest attempt. Use `--max-memory-bytes` to adjust the estimated per-model, per-fold dense allocation limit, which defaults to 256 MiB.

The optional landmark step in the [Colab notebook](../notebooks/benchmark.ipynb) uses the Drive-backed OpenML cache and saves the features, diagnostics, and checkpoint under `metaselect-results/landmarking/<commit>/`. Resume using the same commit and Drive folder.

After extraction completes, compare XGBRegressor and regret-weighted pairwise random forests with and without landmark features using the published scores and family folds.

```sh
python -m src.meta_evaluation.landmarking
```

The offline command requires a feature row for every published split, including splits with blank landmark scores. At least one complete benchmark task must have a finite landmark score. The command writes family-weighted metrics, a paired regret interval, recommendation counts and unique-win recall, and per-split results to `results/landmarking/`.

Both comparisons use the existing model settings. XGBRegressor uses 100 trees, depth 3, learning rate 0.05, the histogram tree method, squared-error objective, seed 42, and one job. Each pairwise forest uses 100 trees, depth 3, and seed 42, with decisive training examples weighted by the absolute macro-F1 difference between the two candidates.

## Run the base classifiers again

For Google Colab, open the [training notebook](../notebooks/benchmark.ipynb) and select a CPU runtime. Start with task 3, then set `tasks = None` to run all 168 tasks. Keep the printed commit ID to resume after a reset. Google Drive stores the cache, checkpoints and evaluation ZIP under `metaselect-openml/` and `metaselect-results/benchmarks/`.

### Local training

This optional step downloads datasets from OpenML and can take a long time. Try one task before running the full [benchmark](../benchmark-protocol.md).

```sh
python -m src.benchmark --task 3 --algorithms decision_tree
python -m src.benchmark --all
```

The runner uses [task metadata](../data/dataset_summary.csv) and [split checksums](../data/splits.csv) to reproduce the holdouts. It prints the batch directory and skips finished runs when you repeat the command with the same settings.

After all 840 attempts, replace BATCH_ID below with the directory name printed by the runner. These commands join the new scores to the [training features](../data/meta_features.csv) and save the comparison inside the batch directory.

```sh
batch="data/benchmarks/BATCH_ID"
python -m src.meta_dataset "$batch"
python -m src.meta_evaluation --table "$batch/meta_dataset.csv"
python -m src.meta_evaluation.supervised --table "$batch/meta_dataset.csv" --extract
```

The [batch metadata](../src/benchmark/metadata.py) includes a hash of the root [benchmark protocol](../benchmark-protocol.md). Its historical environment note predates the current XGBoost pin. Use the versions in the current requirements file and keep the generated session metadata when comparing batches. Hardware, library changes and resource limits can affect timings and completion rates.
