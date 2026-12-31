# MetaSelect · Meta-learning for automatic model selection

**University of Sarajevo · Faculty of Electrical Engineering**<br>
Machine Learning: Supervised Techniques · 2026/2027<br>
Beriz Dautović, Ibrahim Čajlaković, Kerim Fetić and Nedžma Husić

Which classifier should you try first on a new dataset? MetaSelect compares logistic regression, k-nearest neighbors, a decision tree, a random forest and XGBoost. Upload a labeled CSV for a fast estimate based on **168 OpenML tasks** or validate the ranking on your own training rows.

[Research findings](docs/experiments.md) · [Architecture](docs/architecture.md) · [Reproduction guide](docs/reproduction.md)

![Titanic example showing the five ranked classifiers, estimated fit times and measured comparison](docs/assets/titanic.png)

## Quick start

From the project root, using Python 3.13 or 3.14 on macOS or Linux, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose **Titanic → Rank and compare** to rank five classifiers by repeated cross-validation on the training rows, then measure their performance on the held-out rows. **Estimate only** uses benchmark history and skips the candidate fits. Both examples work offline.

For repeated patients, sites or devices, choose their ID in **Advanced settings**. The app keeps linked records together and excludes the ID from predictors. See the [dashboard guide](docs/architecture.md) for limits and timing.

## How often does validation pick the winner?

We checked the first recommendation against the highest held-out macro-F1 on [36 studies](results/stability/README.md) covering 137,813 complete records. Each study used three splits (seeds 41, 83 and 137). Exact ties count as wins. Both rules use 45 validation fits, with five classifiers on three folds across three repeats.

| Test partitions | Conservative (default) | Three-repeat mean |
|---|---:|---:|
| Original evaluation | 58/108 (53.70%) | 59/108 (54.63%) |
| Original test rows after optimization | 58/108 (53.70%) | 58/108 (53.70%) |
| Current splitter throughout | 59/108 (54.63%) | 61/108 (56.48%) |

The faster grouping rule changed 33 test sets. On fixed test rows, the default changed six picks and its mean macro-F1 gap to the winner rose from 0.01110 to 0.01248. An experimental top-two reranker gained seven wins and lost seven on those same splits. We kept the default. No method reached 65%.

**Ranking time.** On an Apple M1 with 9,000 synthetic rows and six numeric predictors, parallel validation cut the median time to a ranking from 6.15 s to 3.10 s across three warm runs. The first parallel run took 4.82 s. These measurements exclude rendering and the five final fits. Concurrent uploads queue for the shared workers.

## Fast estimates on OpenML

Can dataset descriptors improve on always choosing the most frequent winner? Does directly ranking classifiers give better first choices than predicting their scores? How much training time could we avoid by fitting one classifier?

The OpenML benchmark covers 168 tasks in 145 families. Of 840 classifier runs, 823 succeeded. We held out entire dataset families in five folds and evaluated the recommenders on 160 complete tasks. These family-weighted scores use different data and weighting from the 108-split study. **Regret** is the difference between the best measured macro-F1 and the selected classifier’s macro-F1. **Top-1** and **top-3** measure how often the recommendation or shortlist includes a winner. Each of the 137 families with complete comparisons receives equal weight.

| Recommender | Mean regret ↓ | Top-1 ↑ | Top-3 ↑ |
|---|---:|---:|---:|
| Most Frequent | 0.02733 | 41.85% | 86.50% |
| XGBRegressor · original features | 0.02172 | 42.94% | 81.02% |
| XGBRanker · original features | 0.02104 | 43.67% | 82.73% |
| XGBRegressor · mutual information | **0.01690** | 47.93% | 80.17% |
| XGBRanker · Fisher scores | 0.01949 | **50.12%** | 86.01% |
| XGBRegressor · Fisher scores | 0.02324 | 45.62% | **86.74%** |

The [baseline](results/baseline/summary.csv) and [feature comparison](results/supervised/summary.csv) show why the objective matters. The Fisher ranker picked a winner most often among these methods. Regression with mutual information lost less macro-F1 on average when evaluated as a selection rule.

Fitting the Fisher ranker’s first choice in place of all five candidates would have avoided **61.65% of aggregate classifier fit time** across 160 complete tasks. This [calculation](docs/evaluation-protocol.md#fit-time-comparison) excludes validation, recommendation, startup and prediction costs. The dashboard fits all five candidates when you request a comparison.

## How the system works

```mermaid
flowchart LR
    A[OpenML tasks] --> B[Training descriptors]
    A --> C[Five classifier holdout scores and times]
    B --> D[Meta-dataset]
    C --> D
    D --> E[Grouped evaluation]
    D --> F[Fit three meta-models]
    G[Uploaded training rows] --> H[New descriptors]
    H --> I[Fast rank, score and time estimates]
    F --> I
    I --> J[Streamlit dashboard]
    G --> K[Training-only cross-validation]
    K --> J
```

**Rank and compare** shows a provisional estimate while three validation workers run. The default drops the repeat furthest from the median score profile and ranks each candidate by its lower remaining macro-F1. Switching validation methods reuses the initial scores. A timeout during the first batch keeps the historical estimate. A failed optional check keeps the conservative ranking.

The fast estimate uses XGBRanker with Fisher scores for the order and XGBRegressor with mutual information for the card scores. Both modes reuse the same [fit-time estimates](results/training_time/README.md), which were within a factor of two for 71.9% of successful benchmark runs.

## Experiments

| Question | Reports |
|---|---|
| How did we validate the benchmark? | [Pilot and CC18](results/history/README.md) · [Collection decisions](docs/dataset-collection.md) |
| Which methods and features work best? | [Baseline](results/baseline/README.md) · [Supervised features](results/supervised/README.md) · [Ablation](results/ablation/README.md) |
| How much does the amount of training data matter? | [Learning curves](results/learning_curves/README.md) |
| Can alternative selection methods improve results? | [Pairwise voting and portfolios](results/pairwise/README.md) · [Landmarking](results/landmarking/README.md) |
| Does tuning help? | [Mutual information regression](results/tuning/README.md) · [Fisher regression](results/fisher_tuning/README.md) · [Fisher ranking](results/ranker_tuning/README.md) |
| How accurate are runtime estimates? | [Training time](results/training_time/README.md) |

## Reproduce the main results

After installation, run the following offline from the repository root. The first two commands regenerate tracked result files.

```sh
python -m src.meta_evaluation
python -m src.meta_evaluation.supervised
python -m results.stability.replay
python -m pytest -q
```

The [reproduction guide](docs/reproduction.md) covers all experiments, the [Colab notebook](notebooks/benchmark.ipynb) and optional retraining from OpenML. See the [benchmark protocol](benchmark-protocol.md) for classifier settings and the [evaluation protocol](docs/evaluation-protocol.md) for folds, metrics and uncertainty.

## Limitations

Excluding eight incomplete OpenML tasks can underrepresent difficult datasets. Each OpenML task uses one holdout and five fixed classifier configurations. The separate validation study uses complete records and reuses observations across splits. We repeatedly compared methods on the same families, so the observed differences need confirmation on independent datasets. Hardware also affects fit time.

## Data and attribution

The [inventory](data/benchmark_inventory.csv) records OpenML dataset IDs, versions and grouping decisions. The [collection notes](docs/dataset-collection.md) document [OpenML-CC18](https://www.openml.org/s/99) and [TabZilla](https://arxiv.org/abs/2305.02997) provenance.

The [Titanic example](examples/titanic.csv) comes from [OpenML dataset 40945](https://www.openml.org/d/40945). We removed `boat` and `body` because they reveal survival outcomes.

[MiniBooNE](examples/miniboone.csv.gz) comes from Byron Roe (2010), [UCI Machine Learning Repository](https://doi.org/10.24432/C5QC87), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the text to compressed CSV, numbered the features and used the header counts to label 36,499 signal and 93,565 background events.

## Selected references

- Vanschoren (2018), [Meta-Learning: A Survey](https://arxiv.org/abs/1810.03548).
- Brazdil, Soares and Costa (2003), [Ranking Learning Algorithms: Using IBL and Meta-Learning on Accuracy and Time Results](https://doi.org/10.1023/A:1021713901879).
- Feurer et al. (2022), [Auto-Sklearn 2.0: Hands-free AutoML via Meta-Learning](https://www.jmlr.org/papers/v23/21-0992.html).
