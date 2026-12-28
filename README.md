# MetaSelect

### Meta-Learning for Automatic Classification Algorithm Selection

MetaSelect is a machine learning research project that investigates whether the performance of classification algorithms can be predicted from the statistical characteristics of a dataset.

The project explores **meta-learning for algorithm selection**: learning from previous machine learning experiments to recommend suitable algorithms for previously unseen datasets, without requiring exhaustive evaluation of every candidate.

Rather than solving a single classification problem, MetaSelect attempts to learn **which classification algorithms are most likely to solve a given problem effectively**.

## 1. Motivation

Selecting an appropriate machine learning algorithm is a fundamental part of building a predictive system.

Given a new classification dataset, practitioners typically evaluate multiple algorithms using cross-validation, compare their predictive performance, and select the most promising candidate. Although effective, this process can become computationally expensive, particularly when many algorithms, datasets, or hyperparameter configurations are involved.

Furthermore, no single algorithm consistently outperforms every other algorithm across all classification problems. Differences in dataset size, dimensionality, feature distributions, missing values, class imbalance, and other characteristics can affect the relative performance of learning algorithms.

MetaSelect investigates whether information from previous experiments can be used to make algorithm selection more efficient.

The central research question is:

> **Can a meta-learning model recommend high-performing classification algorithms for unseen datasets while reducing the computational cost of algorithm selection?**

The goal is not necessarily to identify the absolute best algorithm every time. Instead, the project investigates whether competitive predictive performance can be achieved at a substantially lower selection cost.

## 2. Project Scope

MetaSelect focuses on **supervised classification problems involving tabular datasets**, including binary and multiclass classification.

The system takes a dataset as input, analyzes its statistical properties, and produces a ranking of candidate classification algorithms.

The initial candidate algorithm portfolio consists of:

| Algorithm                 | Learning approach         |
| ------------------------- | ------------------------- |
| Logistic Regression       | Linear classification     |
| K-Nearest Neighbors (KNN) | Instance-based learning   |
| Decision Tree             | Tree-based classification |
| Random Forest             | Bagging ensemble          |
| XGBoost                   | Gradient-boosted trees    |

This portfolio represents several different learning strategies while remaining computationally manageable for systematic benchmarking.

MetaSelect does not initially target regression, clustering, computer vision, natural language processing, or automated neural architecture search.

It also does not attempt to reproduce a complete AutoML framework. Its scope is specifically **algorithm recommendation and ranking**, rather than full pipeline optimization or unrestricted hyperparameter search.

## 3. Meta-Learning Approach

Traditional supervised learning involves training a model to map input features to target predictions.

Meta-learning operates at a higher level: it uses information about previous learning tasks to improve decisions on new tasks.

In MetaSelect, each original classification dataset is treated as a learning task.

The system uses two levels of learning:

**Base level — Algorithm benchmarking**

Several classification algorithms are trained and evaluated on a collection of datasets. Their predictive performance and computational requirements are recorded.

**Meta level — Algorithm recommendation**

A separate supervised-learning model is trained using dataset characteristics and historical algorithm performance. This model learns to estimate which algorithms are likely to perform well on a new dataset.

Once trained, the meta-model can generate recommendations for new datasets without exhaustively benchmarking the entire candidate portfolio.

## 4. Dataset Collection

The primary data source is **OpenML-CC18**, a curated benchmark suite of 72 classification tasks available through [OpenML](https://www.openml.org/s/99).

OpenML provides a platform for sharing machine learning datasets, tasks, experimental configurations, and results.

OpenML-CC18 was designed to support reproducible comparisons between machine learning algorithms on diverse classification problems.

The project uses OpenML task identifiers to retrieve datasets and preserve their provenance.

Each task contributes information about:

- Dataset characteristics and statistical properties
- Candidate algorithm performance
- Computational cost of training and evaluation
- Experimental configuration and data partitions

The initial data collection is based on OpenML-CC18. The [TabZilla collection and duplicate audit](tabzilla-collection.md) expands the available classification tasks in a separate directory. The published pilot and full results remain the CC18 baseline.

Dataset licenses, provenance, suitability, and potential duplication are considered when constructing the benchmark collection.

## 5. Meta-Feature Extraction

Meta-features are measurable characteristics that summarize an entire dataset.

Unlike ordinary features, which describe individual observations, meta-features describe the learning problem itself.

MetaSelect uses statistical and structural characteristics that can be extracted without training the full portfolio of candidate algorithms.

The initial meta-feature set is organized into five categories.

| Category            | Examples                                                            |
| ------------------- | ------------------------------------------------------------------- |
| General             | Number of samples, features, classes, dimensionality ratio          |
| Feature composition | Numerical feature ratio                                |
| Data quality        | Missing-value ratio, fraction of features containing missing values             |
| Target distribution | Class entropy, majority/minority class proportions, imbalance ratio |
| Statistical         | Skewness, numerical correlations        |

These characteristics form a numerical representation of each dataset.

The choice of meta-features is an experimental design decision. Not every statistical property is necessarily informative for algorithm selection, and irrelevant or redundant features may reduce generalization.

MetaSelect therefore treats meta-feature design as an important part of the research methodology.

**Data leakage prevention:** All meta-features are calculated exclusively from the appropriate training partitions. Held-out evaluation data must not influence the characteristics provided to the recommendation model.

## 6. Base Algorithm Benchmarking

A meta-learning model requires historical evidence of how different algorithms perform on different datasets.

To generate this evidence, each candidate classification algorithm is evaluated on the benchmark datasets under a controlled experimental protocol.

The benchmarking procedure standardizes:

- Data partitioning and cross-validation
- Preprocessing and missing-value handling
- Categorical feature encoding and numerical scaling
- Evaluation metrics
- Random seeds
- Hyperparameter configurations
- Computational resource limits

Preprocessing is fitted exclusively on the relevant training folds to prevent information leakage.

For each dataset-algorithm combination, the benchmark records predictive performance, training time, and any evaluation failures.

**Macro-averaged F1** is the primary predictive performance metric. It supports binary and multiclass classification and gives equal importance to each class, although it remains sensitive to uncertainty on small classes.

Training time and other computational costs are recorded separately.

The resulting benchmark data provides empirical performance estimates for the candidate algorithms.

## 7. Meta-Dataset Construction

The meta-dataset combines dataset characteristics with historical benchmarking results.

Two representations are considered.

### Algorithm Selection as Classification

In the simplest formulation, each dataset is represented by its meta-features and labeled with the highest-performing candidate algorithm.


This formulation is straightforward, but it discards information about the performance differences between algorithms.

For example, two algorithms may achieve nearly identical F1 scores, even though only one receives the winning label.

### Algorithm Performance Prediction

A richer formulation uses observations consisting of a dataset, a candidate algorithm, and its measured performance.

The estimated performances can then be used to rank candidate algorithms.

**MetaSelect adopts performance prediction and algorithm ranking as its primary research direction**, while retaining direct winner classification as a simpler comparison.

This preserves more information from the benchmarking experiments and makes it possible to evaluate recommendation quality beyond exact winner prediction.

## 8. Meta-Models and Baselines

The project compares multiple supervised-learning approaches under the same evaluation protocol.

| Method                   | Role                              |
| ------------------------ | --------------------------------- |
| Single Best Algorithm    | Non-meta-learning baseline        |
| Dummy Classifier         | Simple winner-prediction baseline |
| Random Forest Classifier | Classical meta-learning baseline  |
| XGBoost Regressor        | Algorithm performance prediction  |
| XGBoost Ranker           | Learning-to-rank approach         |

The **Single Best Algorithm** baseline recommends the candidate with the highest average performance across the meta-training datasets, regardless of the characteristics of the new dataset.

This provides an important reference point: a complex recommendation model is only useful if it improves upon simpler strategies.

Random Forest and XGBoost allow the project to investigate tree-based supervised learning for meta-feature analysis and algorithm recommendation.

Learning-to-rank provides an additional formulation in which the objective is to order algorithms by expected suitability rather than simply assign a winning class.

The comparison examines predictive performance, generalization, ranking quality, and computational cost.

## 9. Experimental Protocol

A central requirement is that MetaSelect must generalize to **entirely unseen datasets**, rather than simply recognizing datasets involved in meta-model training.

The experimental methodology therefore separates two levels of evaluation.

### Base-Level Evaluation

Within each original classification dataset, candidate algorithms are evaluated using reproducible training and validation partitions.

Meta-features are computed from training data only.

Algorithm scores are estimated using the same evaluation partitions and metric definitions to make comparisons meaningful.

OpenML provides standardized task splits, which can be used for reproducible benchmarking. Any alternative partitioning strategy must be documented and applied consistently.

### Meta-Level Evaluation

The meta-dataset is partitioned by original dataset or task identity.

All observations originating from the same original dataset are assigned to the same meta-level partition.

This prevents different observations from the same task appearing in both meta-training and meta-testing data.

Model selection and hyperparameter tuning use only meta-training and validation data, while final evaluation uses held-out datasets.

Closely related or duplicated source datasets must also be considered to avoid overly optimistic estimates of generalization.

These controls are necessary to evaluate whether the learned relationships transfer to genuinely new classification problems.

## 10. Evaluation Metrics

The research distinguishes between correctly predicting a winning algorithm and recommending an algorithm that performs competitively.

A recommendation can be practically useful even when it does not exactly match the highest-performing candidate.

MetaSelect evaluates several complementary outcomes.

### Recommendation Quality

**Macro-F1 and confusion matrix**

Measure the ability of winner-classification models to identify the best-performing algorithm and reveal systematic prediction errors.

**Top-k accuracy**

Measures whether the observed best algorithm appears among the first (k) recommendations.

**Ranking quality**

Ranking-aware metrics, such as normalized discounted cumulative gain (NDCG), measure how effectively a model orders candidates when using algorithm performance as relevance.

### Predictive Performance Regret

Performance regret measures the difference between the best observed candidate performance and the performance obtained by following the recommendation.

Lower regret indicates better recommendations.

A regret of zero means the selected algorithm matches the best observed performance for that dataset.


## 11. Interactive Demonstrator

MetaSelect includes an interactive demonstrator for automated classification algorithm selection. Users can upload a tabular dataset and receive a ranking of candidate algorithms based on their statistical characteristics.

The application is intended to provide:

- CSV dataset upload
- Selection of the target variable
- Basic dataset analysis
- Automatic meta-feature extraction
- Ranked classification algorithm recommendations
- Predicted performance estimates, where supported
- Relevant runtime or computational-cost information

The application is planned as a Python-based interactive interface, with Streamlit as the preferred implementation framework.

The demonstrator illustrates the research methodology and is not intended to replace established production AutoML systems.

Recommendations are estimates based on historical benchmarking data, not guarantees of performance.

## 12. Reproducibility and Research Outputs

Reproducibility is a central objective of MetaSelect.

The project is structured to preserve the information needed to understand, inspect, and reproduce the experimental results.

Its intended research outputs include:

- Scripts for dataset acquisition and preprocessing
- Extracted meta-features and dataset metadata
- Base-algorithm benchmarking results
- Training and evaluation partition definitions
- Trained meta-models and their configurations
- Model comparison results and visualizations
- Computational-cost and regret analysis
- An interactive algorithm recommendation demonstrator
- A research report describing methodology, findings, and limitations

Experimental configurations, library versions, random seeds, and dataset identifiers are documented to make the results traceable.

Any excluded datasets, failed algorithm runs, or other experimental limitations are recorded rather than silently omitted.

## 13. Research Background and References

MetaSelect builds on research in meta-learning, algorithm selection, automated machine learning, and reproducible benchmarking.

The following publications provide the primary theoretical and methodological background.

**[1] Vanschoren, J. — Meta-Learning: A Survey (2018).**

A broad introduction to learning from previous machine learning tasks, including dataset characterization, meta-data, and approaches to transferring experience across learning problems.

[https://arxiv.org/abs/1810.03548](https://arxiv.org/abs/1810.03548)

**[2] Brazdil, P. B., Soares, C., & Costa, J. P. — Ranking Learning Algorithms: Using IBL and Meta-Learning on Accuracy and Time Results (2003).**

An influential study of ranking learning algorithms using meta-learning, taking both predictive accuracy and execution time into consideration.

[https://doi.org/10.1023/A:1021713901879](https://doi.org/10.1023/A:1021713901879)

**[3] Bischl, B., et al. — ASlib: A Benchmark Library for Algorithm Selection (2016).**

Introduces a standardized benchmark framework for algorithm selection and provides a methodological foundation for evaluating algorithm-selection systems.

[https://arxiv.org/abs/1506.02465](https://arxiv.org/abs/1506.02465)

**[4] Feurer, M., et al. — Auto-Sklearn 2.0: Hands-free AutoML via Meta-Learning (2022).**

Investigates meta-learning, portfolio selection, and efficient computational budget allocation in automated machine learning.

[https://www.jmlr.org/papers/v23/21-0992.html](https://www.jmlr.org/papers/v23/21-0992.html)

**[5] Gijsbers, P., et al. — AMLB: an AutoML Benchmark (2024).**

Presents a reproducible framework for comparing AutoML systems, emphasizing fair evaluation, computational cost, and the limitations of benchmarking studies.

[https://www.jmlr.org/papers/v25/22-0493.html](https://www.jmlr.org/papers/v25/22-0493.html)

### Additional Resources

- [OpenML](https://www.openml.org/) — Machine learning datasets, tasks, and experimental results
- [OpenML-CC18](https://www.openml.org/s/99) — Curated classification benchmark suite

## Current Collection Pipeline

Run `.venv/bin/python -m src.datasets --limit 10` for a pilot or use
`--limit 72` to request the full suite. Tasks are attempted in ascending ID order;
the default ten-task sample is for development, not a representative research sample.

Extraction schema version 2 separates predictive inputs from provenance:

| Output | Contents |
| --- | --- |
| `meta_features.csv` | `task_id`, `split_id`, and the explicit `FEATURE_COLUMNS` predictor allowlist |
| `dataset_summary.csv` | Source IDs, name, version, target, checksum, categorical overrides, counts, and split audit information |
| `run_metadata.json` | Suite, software versions, seeds, extraction settings, and collection outcomes |
| `splits/task_<id>.json` | Exact positional training/test indices and split settings |
| `failed_datasets.csv` | Failed tasks, stages, and reasons |

IDs are join/grouping keys, never predictors. Select model inputs using
`FEATURE_COLUMNS` from `src.meta_features`, not all numeric CSV columns.
Dataset URLs can be reconstructed from dataset IDs. Checksums are recorded as
reported by OpenML; they are not independently verified or a near-duplicate detector.

The compact feature set keeps dataset size, class count, numeric ratio,
dimensionality ratio, missing-cell ratio, fraction of columns with missing values,
maximum per-column missing ratio, class proportions, imbalance, class entropy,
absolute skewness, and absolute correlation. Numeric/categorical counts and the
complementary categorical ratio are omitted as redundant. Mean numeric standard
deviation is omitted because it depends on measurement units across datasets.
Missingness amount and spread are retained because they describe different patterns.
Infinite numeric values count as missing.

Undefined skewness and correlation are stored as missing CSV values, not zero.
Future meta-model pipelines must fit any imputation on meta-training datasets only,
with an explicit policy for entirely missing columns. Compare feature subsets using
grouped validation within meta-training data before evaluating held-out datasets.

The extractor accepts `categorical_columns` to override numeric dtype inference.
Collection uses OpenML's categorical indicators. The future CSV interface must allow
users to declare integer-coded categorical columns using the same mechanism.

The current protocol uses a seeded 80/20 stratified holdout, not official OpenML
splits. If stratification is impossible, a recorded seeded shuffle fallback is used;
a partition missing any target class in training is rejected. Features describe only
the saved training partition. Future benchmarking must use these same partitions,
fit preprocessing on training data only, and record missing evaluation classes where
relevant to interpretation of macro-F1. A switch to cross-validation requires matching
features and scores to the corresponding training partitions.

Keep each collection in its own folder. Collecting again in the same folder
replaces its CSV files.

### Results for all 72 tasks

We tried five models on each of 72 tasks. [The table](data/processed/meta_dataset.csv)
has one row per attempt. XGBoost ran out of time twice, so 358 of the 360 rows
have a score. The [report](reports/cc18-report.md) compares the 70 tasks where
all five models finished.

Rebuild the table from the saved results without training again.

```bash
python -m src.meta_dataset reports/cc18
```

Use `training_data(table)` from `src.meta_dataset` to get the 358 rows with scores.
The inputs are 14 facts about the training data and the model name. The score
we want to predict is `macro_f1`. Keep rows with the same `dataset_group_id`
together when you split the table for testing.

The [ten-task pilot](reports/pilot-report.md) has its own table.
Use `python -m src.meta_dataset reports/pilot --pilot` to rebuild it.

### Build the expanded meta-dataset

The [expanded table](data/tabzilla/meta_dataset.csv) contains 823 measured
scores from 840 attempts. All five candidates finished on 160 tasks across
137 families. See the [benchmark report](reports/tabzilla-report.md) for the
failures and base classifier comparisons. Rebuild from the compact exports with
`python -m src.meta_dataset reports/tabzilla --expanded`.

To verify scores independently, extract the full Drive batch locally. Point
`batch` at the directory containing `metadata.json` and `results.csv`. Keep
`predictions/` and `splits/` alongside them for independent score verification.

```sh
batch="data/benchmarks/tabzilla/<batch-id>"
python -m src.meta_dataset "$batch" --check-additions
python -m src.meta_dataset "$batch" --expanded
```

The first command checks a snapshot without writing anything. The second
requires all 480 new outcomes, including failures. It combines them with the
360 CC18 outcomes in `reports/cc18` and writes `data/tabzilla/meta_dataset.csv`.
The original pilot and CC18 tables stay separate. See the
[expanded import checks](tabzilla-collection.md#expanded-meta-dataset) before
using the new table. The original CC18 reports remain separate.

## Dashboard

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV and pick the column to predict. `XGBRanker` orders the five models from
the 14 meta-features. The app then trains all five on one 80/20 split and shows a
comparison table, charts and error analysis. Without a file it uses
[Titanic](examples/titanic.csv) from OpenML dataset 40945, without the `boat` and `body`
columns because they reveal who survived. The other pages read the saved reports.

[App](app.py) · [Upload functions](src/automl.py) · [Tests](tests/test_automl.py)

## Train and compare five models

Suppose we want to predict whether a customer will cancel. We can try five models
on the same customers and see which one does best. Over many datasets, those
scores will help MetaSelect learn which model to try first on a new dataset.

### Try one model

Each training row below is a customer. Age and job are the inputs. The answer
is “yes” if the customer cancelled. Job codes 1 and 2 stand for different jobs.

```python
import pandas as pd
from src.pipelines import build_pipeline

train = pd.DataFrame({"age": [20, 25, 30, 35, 40], "job": [1, 2, 1, 2, 1]})
answers = ["no", "yes", "no", "yes", "no"]
test = pd.DataFrame({"age": [None], "job": [99]})

model = build_pipeline("knn", categorical_columns=["job"])
model.fit(train, answers)
print(model.predict(test)[0])  # no: three of the five neighbors stayed
```

The test customer has no age. The model uses 30, the middle age from training.
Job 99 is new, so both “is this job 1?” and “is this job 2?” get a zero.
The customer still gets a prediction.

### Compare the models

Logistic Regression, KNN, Decision Tree, Random Forest, and XGBoost all use the
same two calls. Train each one with `fit()` on the same training rows. Then use
`predict()` on the same test rows and compare the guesses with the real answers.
Call `resolved_config()` to see the settings used for each model.

[Model code](src/pipelines/algorithms) · [Tests](tests/test_pipelines.py)

## Where to find the code

- [Dataset collection](src/datasets/collection.py) loads classification tasks and saves their summaries and training meta-features. Run it with `python -m src.datasets`.
- [OpenML loading](src/datasets/loader.py) and [split handling](src/datasets/splits.py) are shared by collection and benchmarking.
- [The inventory](src/benchmark/inventory.py) uses [dataset audits](src/datasets/audit.py) and [dataset groups](src/datasets/groups.py). Run `python -m src.benchmark.inventory` to rebuild `data/processed/benchmark_inventory.csv`.
- [The benchmark loop](src/benchmark/runner.py) selects pending tasks and candidates. [Execution](src/benchmark/execution.py) enforces the deadline for each [worker](src/benchmark/worker.py), which fits the model, predicts and scores it.
- [Results](src/benchmark/results.py) saves outcomes and predictions. [Metadata](src/benchmark/metadata.py) identifies each experiment and records its settings.

## Compare recommendation strategies

Run `python -m src.meta_evaluation --expanded` to evaluate the five unchanged
strategies on the combined collection. The [expanded results](reports/meta-evaluation/expanded/README.md)
cover 160 complete tasks in 137 families. XGBRanker had the lowest family-weighted
regret (0.02104). XGBRegressor had the lowest task-weighted regret (0.02106).

Run `python -m src.meta_evaluation.supervised` to compare the original 14 features
with [mutual information and Fisher scores](reports/meta-evaluation/supervised/README.md)
on the same folds.

For CC18, run `python -m src.meta_evaluation --pilot` to check the pipeline, then
`python -m src.meta_evaluation` for the full comparison using saved results.
The [evaluation protocol](meta-evaluation-protocol.md) describes how Single
Best, the most frequent winner, Random Forest, XGBRegressor and XGBRanker
use the same grouped folds. The [comparison](reports/meta-evaluation/full/summary.csv)
covers 70 complete tasks. The [XGBRanker results](reports/meta-evaluation/full/rankings.csv)
show relative scores and ranks for all five algorithms on those tasks.
The [XGBRegressor predictions](reports/meta-evaluation/full/predictions.csv)
cover all 72 tasks, with [score errors](reports/meta-evaluation/full/score_errors.csv)
calculated over the 358 measured candidates.

## Benchmark saved holdouts

Install the project dependencies and run from the repository root. Start with a
single task, select several tasks and models, or run the full collection.

```bash
python -m pip install -r requirements.txt
python -m src.benchmark --task 3
python -m src.benchmark --tasks 3 11 12 --algorithms decision_tree xgboost
python -m src.benchmark --all
```

The runner reads `data/processed/dataset_summary.csv` and the split files it
references. Use `--collection PATH` for another collector output directory.
The collector and runner share [the OpenML loader](src/datasets/loader.py) and
cache downloads in `data/cache/openml`. Pass `--cache-dir PATH` to either command
to reuse a different cache. Only the collector creates splits. The benchmark
uses the saved positions even when it needs to download the original data.

The runner allows 10 minutes per task to validate the split, load or download
the data from OpenML and stage a local snapshot. If preparation times out,
each pending candidate gets an `invalid_input` result with the failing stage
and a `TimeoutExpired` error. The runner then continues to the next task.

Every candidate reads that snapshot in a fresh process with one computational thread, the
runtime's available RAM and a 30-minute deadline including local reads.
See the [benchmark protocol](benchmark-protocol.md) for scoring and timing.

### Resume and inspect

Repeat the command with the same output directory to resume. You can extend
the task and algorithm selection. Each saved outcome, including a failure, is
skipped. An interruption before the CSV update leaves the pair pending.
Run one writer at a time per batch. Use a fresh `--output PATH` to deliberately
rerun a recorded failure.

The runner prints the batch directory under `data/benchmarks/` or `--output`.
The batch ID depends on the collection, protocol, runner and pipeline sources,
software versions, and estimator overrides. For a separate experiment, pass
`--config settings.json` containing e.g. `{"decision_tree": {"max_depth": 4}}`.
Keep the same file when extending that experiment.

- `metadata.json` records resolved parameters by configuration, input and
  source hashes, execution settings, software versions and session hardware.
- `results.csv` records each run, its scores, timings, class support, warnings
  and failure details. Failed runs have empty scores and phase timings.
- `predictions/<run_id>.json` pairs ordered test positions with original labels
  and predictions. Recompute macro-F1 using the CSV's full `training_labels`
  list and `zero_division=0`, including classes absent from the test set.

### Train on Colab

1. Open [benchmark_colab.ipynb](notebooks/benchmark_colab.ipynb) with a CPU
   runtime and connect Google Drive. Save the commit ID printed during checkout.
   The isolated environment pins Python 3.13.9 and XGBoost 3.4.1.
2. Run the default TabZilla smoke test on Iris, Sonar, Dermatology, Colic and
   Mushroom. Inspect the 25 outcomes and run the score verification cell.
3. After checking the smoke test, set `tasks = None` and repeat steps 4–6 of
   the notebook. The task list comes from the 96 `added` entries in the
   [decision ledger](data/tabzilla/decisions.csv). The full target is **480
   outcomes**, including recorded failures. The runner skips completed pairs,
   leaving 455 after a completed smoke test. Avoid `--all` on the TabZilla
   command line because it includes the original 72 tasks as well.
4. After a reset, set `revision` to the same commit ID, restore the selection
   and rerun the notebook. Keep dependencies and overrides fixed. Confirm the
   printed batch directory matches. Use only one running notebook per batch.

The notebook stores the OpenML cache in `My Drive/metaselect-openml` and the
new batches in `My Drive/metaselect-results/tabzilla/<batch_id>`. Keep the
whole batch including metadata, predictions and verified splits for issue #28.
See [TabZilla benchmark preparation](tabzilla-collection.md#benchmark-readiness)
for split restoration and memory limits. No collection run is required.

For CC18, set `collection = "cc18"` and `tasks = [3]` or `None` for all 72
tasks. This uses the original split files and `My Drive/metaselect-results`.
Changes to runner code or protocol create a new batch. Use the original
checkout and environment to resume a historical run.
