# MetaSelect · Meta-learning for automatic model selection

**University of Sarajevo · Faculty of Electrical Engineering**<br>
Machine Learning: Supervised Techniques · 2026/2027<br>
Beriz Dautović, Ibrahim Čajlaković, Kerim Fetić and Nedžma Husić

Which classifier should you try first on a new dataset? MetaSelect learns from **168 OpenML classification tasks** to recommend logistic regression, k-nearest neighbors, a decision tree, a random forest or XGBoost. Upload a labeled CSV to get a ranking, estimate fit times and check the recommendation against all five classifiers.

[Research findings](docs/experiments.md) · [Architecture](docs/architecture.md) · [Reproduction guide](docs/reproduction.md)

![Titanic example showing the five ranked classifiers, estimated fit times and measured comparison](docs/assets/titanic.png)

## Quick start

From the project root, using Python 3.14 on macOS or Linux, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose **Titanic → Rank and compare** to rank five classifiers by repeated cross-validation on the training rows, then measure their performance on the held-out rows. **Estimate only** uses benchmark history and skips the candidate fits. Both examples work offline.

For repeated patients, sites or devices, choose their ID in **Advanced settings**. The app keeps linked records together and excludes the ID from predictors. See the [dashboard guide](docs/architecture.md) for limits and timing.

## Research questions and findings

Can dataset descriptors improve on always choosing the most frequent winner? Does directly ranking classifiers give better first choices than predicting their scores? How much training time could we avoid by fitting one classifier?

We held out entire dataset families in five folds. **Regret** is the difference between the best measured macro-F1 and the selected classifier’s macro-F1. **Top-1** and **top-3** measure how often the recommendation or shortlist includes a winner. Each of the 137 families with complete comparisons receives equal weight.

| Recommender | Mean regret ↓ | Top-1 ↑ | Top-3 ↑ |
|---|---:|---:|---:|
| Most Frequent | 0.02733 | 41.85% | 86.50% |
| XGBRegressor · original features | 0.02172 | 42.94% | 81.02% |
| XGBRanker · original features | 0.02104 | 43.67% | 82.73% |
| XGBRegressor · mutual information | **0.01690** | 47.93% | 80.17% |
| XGBRanker · Fisher scores | 0.01949 | **50.12%** | 86.01% |
| XGBRegressor · Fisher scores | 0.02324 | 45.62% | **86.74%** |

The [baseline](results/baseline/summary.csv) and [feature comparison](results/supervised/summary.csv) show why the objective matters. The Fisher ranker picked a winner most often among these methods. Regression with mutual information lost less macro-F1 on average when evaluated as a selection rule.

Fitting only the Fisher ranker’s first choice would have avoided **61.65% of aggregate classifier fit time** across 160 complete tasks. This [calculation](docs/evaluation-protocol.md#fit-time-comparison) excludes recommendation, startup and prediction costs.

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

**Rank and compare** uses three shared three-fold validation runs. On the 160 historical tasks, replaying the training scores reached **68.00%** family-weighted exact top-1, compared with **50.12%** for the fast ranker. The historical data include overlapping records. On 30 separate UCI studies, the corresponding results were **46.67%** and **38.89%**. See the [local evaluation journal](JOURNAL.md) for the test design and limitations.

## Experiments

| Question | Reports |
|---|---|
| How often does validation pick the exact winner? | [Matched comparisons](results/matched/README.md) · [Near ties and paired rechecks](results/stability/README.md) |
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
python -m pytest -q
```

The [reproduction guide](docs/reproduction.md) covers all experiments, the [Colab notebook](notebooks/benchmark.ipynb) and optional retraining from OpenML. See the [benchmark protocol](benchmark-protocol.md) for classifier settings and the [evaluation protocol](docs/evaluation-protocol.md) for folds, metrics and uncertainty.

## Limitations

Only 823 of 840 classifier runs succeeded. Excluding incomplete tasks can underrepresent difficult datasets. Each task uses one holdout and five fixed classifier configurations. We repeatedly compared methods on the same families, so the observed differences need confirmation on independent datasets. Hardware also affects fit time.

## Data and attribution

The [inventory](data/benchmark_inventory.csv) records OpenML dataset IDs, versions and grouping decisions. The [collection notes](docs/dataset-collection.md) document [OpenML-CC18](https://www.openml.org/s/99) and [TabZilla](https://arxiv.org/abs/2305.02997) provenance.

The [Titanic example](examples/titanic.csv) comes from [OpenML dataset 40945](https://www.openml.org/d/40945). We removed `boat` and `body` because they reveal survival outcomes.

[MiniBooNE](examples/miniboone.csv.gz) comes from Byron Roe (2010), [UCI Machine Learning Repository](https://doi.org/10.24432/C5QC87), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the text to compressed CSV, numbered the features and used the header counts to label 36,499 signal and 93,565 background events.

## Selected references

- Vanschoren (2018), [Meta-Learning: A Survey](https://arxiv.org/abs/1810.03548).
- Brazdil, Soares and Costa (2003), [Ranking Learning Algorithms: Using IBL and Meta-Learning on Accuracy and Time Results](https://doi.org/10.1023/A:1021713901879).
- Feurer et al. (2022), [Auto-Sklearn 2.0: Hands-free AutoML via Meta-Learning](https://www.jmlr.org/papers/v23/21-0992.html).
