# MetaSelect

MetaSelect recommends a classifier for a new table. It uses results from 168 OpenML classification tasks to predict which of five algorithms will work best.

## Try the dashboard

Run these commands from the project root. We tested the project with Python 3.14.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose [Titanic](examples/titanic.csv) for a quick run or [MiniBooNE](examples/miniboone.csv.gz) to compare training times on 130,064 particle events with 50 features. Both examples work offline. You can also upload a CSV and choose the column to predict.

For the timing demo, select **MiniBooNE**, keep **All five models in sequence** and click **Rank and compare**. The app fits all five classifiers once and shows how much fit time you would have saved by fitting only the top recommendation. The comparison excludes recommendation, prediction and worker startup. This example allows up to ten minutes per classifier and excludes the MiniBooNE family from the models that predict rank, score and time.

MiniBooNE comes from Byron Roe (2010), [UCI Machine Learning Repository](https://doi.org/10.24432/C5QC87), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the original text file to compressed CSV, numbered the features and used the header counts to label 36,499 signal events (1) and 93,565 background events (0).

**Estimate only** ranks the classifiers and estimates their training times without fitting them on your data. **Rank and compare** also trains all five on the same split so you can check the recommendation and compare estimated and measured times.

### Balance performance and training time

The dashboard shows predicted macro-F1 as a percentage. A score of 80% represents macro-F1 of 0.80. Accuracy is a separate measurement, and the predictions do not express confidence in the recommendation.

- **Top recommendation** is the first classifier chosen by XGBRanker + Fisher. XGBRegressor + MI estimates macro-F1 independently, so another card can have a higher estimate.
- **Fastest fit** has the shortest estimated training time.
- **Best trade-off** is the fastest classifier within the allowed drop from the top recommendation’s estimated score. The fixed margin of 2 percentage points admits scores of 88% and above when the leader scores 90%. A classifier that wins multiple categories appears on one card. The dashboard shows predicted macro-F1 only on cards. Numbered badges show all five classifiers in recommendation order. The fit-time chart follows the same order.

The tolerance applies to predictions. Actual differences can be larger. Across held-out benchmark runs, the [regressor's mean absolute error](results/supervised/README.md) was 12.8 percentage points. Use **Rank and compare** to check measured scores and fit times alongside the predictions.

### Compare training times

Choose one classifier or all five in sequence as the reference. A model taking 3 seconds against a 10-second reference uses **70% less training time**. Changing the reference reuses the current results. If any fit fails, the measured comparison against all five is unavailable. You can still compare successful fits against each other.

A separate XGBRegressor predicts fit time, including preprocessing. The quality ranking remains independent of timing. Estimates reflect benchmark hardware and exclude prediction, worker startup and the cost of making the recommendation. Local measurements can differ substantially.

Run `python -m src.meta_evaluation.training_time` to reproduce the [training time evaluation](results/training_time/README.md) offline.

## How it works

1. **Describe the data.** Reserve 20% of each dataset for testing. Calculate [14 features](src/meta_features.py) on the training rows, including class imbalance, missing values and the number of predictors.
2. **Measure the classifiers.** Train logistic regression, k-nearest neighbors, a decision tree, a random forest and XGBoost. Score each on the held-out rows using macro-F1, which gives every class equal weight.
3. **Learn to recommend.** Each row of the [meta-dataset](data/meta_dataset.csv) pairs a dataset description with one classifier and its outcome. XGBRanker uses the 14 descriptors and two Fisher summaries to rank classifiers, training on complete five-classifier splits. XGBRegressor uses the 14 descriptors and four mutual information summaries to estimate macro-F1 for the trade-off decision and cards. Both use features extracted from training rows only.
4. **Evaluate the recommendation.** Divide the tasks into five folds, keeping related datasets together. Train on four folds and recommend classifiers for the fifth. Repeat until each fold has been held out once.

Of 840 runs, 823 produced scores. All five classifiers finished on 160 tasks from 137 dataset families. We use those complete comparisons to measure **regret**, the difference between the best available macro-F1 and the recommended classifier’s score. For example, choosing a classifier that scores 0.85 when the best scores 0.90 gives a regret of 0.05.

With the original 14 features, XGBRanker had the lowest average regret when each family counted equally (0.02104). XGBRegressor had the lowest average when each task counted equally (0.02106). See the [baseline results](results/baseline/README.md) for all five recommendation methods.

## Reproduce the results

The saved table is enough to evaluate the recommenders and run the tests offline.

```sh
python -m src.meta_evaluation
python -m src.meta_evaluation.supervised
python -m pytest -q
```

The evaluation checks the published table against its checksum and writes the comparison to [results/baseline/](results/baseline/). The [inventory](data/benchmark_inventory.csv) defines the dataset families used to assign folds.

## Experiment with mutual information and Fisher scores

The second command compares the original 14 features with three additions on the same five folds. It tests four mutual information summaries, two Fisher scores, and all six together. The [saved features](data/supervised_features.csv) come from training rows only.

XGBRegressor with mutual information achieved the lowest family-weighted regret (0.01690). XGBRanker with Fisher scores picked a winning classifier most often (50.12%). These findings are exploratory. Regret measures the cost of the first choice. Use mean absolute error to judge the score estimates.

### Explore the benchmark

- **Recommenders** compares 19 distinct configurations across the same 137 families. Teal marks the Upload model.
- **Datasets** reproduces score predictions with each task’s family held out and shows saved fit-time predictions for successful runs. The per-task comparison includes methods with published individual recommendations.
- **Algorithms** compares measured macro-F1, median fit times, wins and held-out recommendations on complete tasks. Each task counts once, and tied winners each receive a win. The failure list includes incomplete tasks.

See the [experiment report](results/supervised/README.md) for the method and uncertainty estimates. To recalculate the six features from OpenML and update the comparison, run `python -m src.meta_evaluation.supervised --extract`.

## Tune the recommender

Run `python -m src.meta_evaluation.tuning --jobs 5` to compare the fixed model with 540 configurations using nested family folds. **Recommenders → Grid search and training diagnostics** shows learning curves, heatmaps and winner recall. The [experiment report](results/tuning/README.md) explains why the fixed model remains the default.

Run `python -m src.meta_evaluation.tuning --ranker --jobs 5` to repeat the grid search for XGBRanker with Fisher scores. The [ranker comparison](results/ranker_tuning/README.md) evaluates top-1, regret and macro winner recall as separate selection objectives.

Run `python -m src.meta_evaluation.tuning --fisher --jobs 5` for the [XGBRegressor + Fisher experiment](results/fisher_tuning/README.md). It adds top-three coverage as a tuning objective and compares three-classifier shortlists with Most Frequent using measured fit times.

Run `python -m src.meta_evaluation.learning_curves` to measure how training set size affects the three fixed recommenders. See [the results and sampling protocol](results/learning_curves/README.md) or explore **Recommenders → Does more training data help?**.

## Extract landmark features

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

The optional landmark step in the [Colab notebook](notebooks/benchmark.ipynb) uses the Drive-backed OpenML cache and saves the features, diagnostics, and checkpoint under `metaselect-results/landmarking/<commit>/`. Resume using the same commit and Drive folder.

After extraction completes, compare XGBRegressor and regret-weighted pairwise random forests with and without landmark features using the published scores and family folds:

```sh
python -m src.meta_evaluation.landmarking
```

The offline command requires a feature row for every published split, including splits with blank landmark scores. At least one complete benchmark task must have a finite landmark score. The command writes family-weighted metrics, a paired regret interval, recommendation counts and unique-win recall, and per-split results to `results/landmarking/`.

Both comparisons use the existing model settings. XGBRegressor uses 100 trees, depth 3, learning rate 0.05, the histogram tree method, squared-error objective, seed 42, and one job. Each pairwise forest uses 100 trees, depth 3, and seed 42, with decisive training examples weighted by the absolute macro-F1 difference between the two candidates.

The five landmark features improved top-3 and NDCG for both recommenders and recovered no additional unique KNN or Logistic Regression wins. Both paired 95% regret intervals include zero. See the [landmarking report](results/landmarking/README.md) for the results, extraction costs, and limitations.

## Feature importance and ablation

Run `python -m src.meta_evaluation.ablation` to see which features the recommenders rely on. The experiment shuffles each feature on held-out tasks, then retrains without it. It repeats both checks for related features together. See the [findings and confidence intervals](results/ablation/README.md) or [all comparisons](results/ablation/summary.csv).

## Pairwise voting and classifier portfolios

Run `python -m src.meta_evaluation.pairwise` to compare ten pairwise classifiers with and without weighting by the difference in macro-F1. The same command checks all 31 nonempty subsets of the five classifiers. See the [results](results/pairwise/README.md) for winner recall, the effect of removing each algorithm and the potential of a two-model shortlist.

## Run the base classifiers again

For Google Colab, open the [training notebook](notebooks/benchmark.ipynb) and select a CPU runtime. Start with task 3, then set `tasks = None` to run all 168 tasks. Keep the printed commit ID to resume after a reset. Google Drive stores the cache, checkpoints and evaluation ZIP under `metaselect-openml/` and `metaselect-results/benchmarks/`.

### Local training

This optional step downloads datasets from OpenML and can take a long time. Try one task before running the full [benchmark](benchmark-protocol.md).

```sh
python -m src.benchmark --task 3 --algorithms decision_tree
python -m src.benchmark --all
```

The runner uses [task metadata](data/dataset_summary.csv) and [split checksums](data/splits.csv) to reproduce the holdouts. It prints the batch directory and skips finished runs when you repeat the command with the same settings.

After all 840 attempts, replace BATCH_ID below with the directory name printed by the runner. These commands join the new scores to the [training features](data/meta_features.csv) and save the comparison inside the batch directory.

```sh
batch="data/benchmarks/BATCH_ID"
python -m src.meta_dataset "$batch"
python -m src.meta_evaluation --table "$batch/meta_dataset.csv"
python -m src.meta_evaluation.supervised --table "$batch/meta_dataset.csv" --extract
```
