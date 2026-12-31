# Implementation and dashboard guide

## Building the research data

1. The [dataset code](../src/datasets/) loads an OpenML task and reconstructs the partition in the [split ledger](../data/splits.csv). The [pipelines](../src/pipelines/) learn imputation and one-hot encoding on training rows. Logistic regression and KNN also standardize numeric predictors.
2. The [benchmark runner](../src/benchmark/runner.py) schedules each candidate. [Worker execution](../src/benchmark/execution.py) isolates individual runs so a timeout or failure can be recorded. Fit time includes preprocessing. Prediction time is recorded separately.
3. [Meta-dataset construction](../src/meta_dataset.py) joins outcomes to [training descriptors](../data/meta_features.csv) by task and split. Each of the 168 descriptions appears on five candidate rows. The algorithm field distinguishes them. The [published table](../data/meta_dataset.csv) retains failures so coverage can be audited.
4. [Grouped evaluation](../src/meta_evaluation/) combines these rows with family assignments and optional [supervised](../data/supervised_features.csv) or [landmark](../data/landmark_features.csv) features. The [research dashboard code](../src/research.py) reads saved results for analysis. The [evaluation protocol](evaluation-protocol.md) explains when measurements are held out.

## Following an upload

In [app.py](../app.py), select a target and check **Advanced settings** for identifiers, names and numeric category codes. The app initially suggests ignoring high-cardinality text fields. Remove predictors that reveal the answer, even when they look like ordinary numeric columns.

For repeated subjects, select **Keep rows together by ID**. The app excludes that column from predictors and groups linked IDs, duplicate profiles and potential matches after median imputation. Grouped data need five independent groups. When at least 99% of rows represent distinct groups, the splitter stratifies by the first label in each group.

**Rank and compare** runs [validation](../src/validation.py) on the training partition. Three workers each score five classifiers on the same three folds within a repeat. Preprocessing is fitted separately in each fold. The default drops the repeat furthest from the median scores, then ranks each classifier by its lower remaining macro-F1. The displayed win count includes ties across all three repeats.

**Advanced settings** can average three repeats, add two five-fold repeats, or recheck close leaders. The session reuses the initial 45 fits for unchanged inputs. Use historical tie-breaking with data independent of the [reference datasets](../data/screened_history.csv). Fit-time comparisons exclude validation.

Uploads queue for the shared workers. If initial validation times out after 60 seconds, the dashboard keeps the fast estimate. A timeout, memory limit or infeasible split during an optional check leaves the initial conservative ranking in place.

### Fast estimates

[automl.py](../src/automl.py) uses the recommendation history to produce the initial estimate. Here `table` includes the supervised descriptors.

```python
X, y, train, test, features = prepare(data, target, categorical, ignored)
ranking = rank_algorithms(features, table)
best, fastest, tradeoff = recommendations(ranking, tolerance_pp=2.0)
```

`prepare` drops rows with missing targets, separates predictors and labels, checks the 50-class limit, splits the rows and checks the dense matrix memory requirement. Only training rows reach [descriptor extraction](../src/meta_features.py) and [supervised feature extraction](../src/supervised_features.py).

`rank_algorithms` creates five copies of the new description. Each receives a different one-hot candidate identifier. The models fit on the benchmark history at recommendation time. The five identity columns ensure that the same dataset can receive five different predictions.

| Output | Input before identity columns | Training target and eligible rows |
|---|---|---|
| Order | 14 descriptors + 2 Fisher summaries | Pairwise relevance from measured macro-F1, five contiguous rows per complete task |
| Card score | 14 descriptors + 4 mutual information summaries | Macro-F1 for every successful candidate, including partial tasks |
| Fit time | 14 descriptors | Natural log of positive fit seconds, converted back by exponentiation |

The ranker sorts by relevance. The app reorders the other two predictions to match and clips estimated macro-F1 to [0, 1]. A card showing 80% represents estimated macro-F1 of 0.80. It gives neither accuracy nor a probability of winning.

## Reading a recommendation

- **Top recommendation** is first in the displayed ranking.
- **Fastest fit** minimizes estimated fit time across all five candidates.
- **Best trade-off** minimizes estimated fit time among candidates at most two percentage points below the first choice’s estimated score. If that estimate is 90%, every estimate of at least 88% qualifies, including one above 90%. One card can carry several labels.

**Estimate only** stops after recommendation. **Rank and compare** passes the same train and test indices to each model through `train_models`. The app compares predictions on the held-out rows and reports actual fit times. Ordinary uploads allow 60 seconds per candidate. If a fit fails, the five-model time comparison is unavailable. Successful candidates can still be compared individually.

## Try the examples

Use [Titanic](../examples/titanic.csv) for a quick run. For a larger timing demonstration select **MiniBooNE**, keep **All five models in sequence** and click **Rank and compare**. The built-in example contains 130,064 observations and 50 features. The app removes family `openml_41150` from all three meta-models and allows 600 seconds per candidate. This exclusion applies to the built-in example. Uploading a copy of a benchmark dataset does not trigger automatic family matching.

Changing the time reference reuses the measured results. A 3-second fit against a 10-second reference represents 70% less fit time. Hardware, prediction cost and worker startup can change end-to-end runtime substantially.

## Research views

**Recommenders** compares saved methods, tuning diagnostics and learning curves. Teal identifies the fast ranker. **Datasets** shows individual held-out predictions. **Algorithms** counts measured wins, fit times and first choices on complete tasks. Each tied winner receives credit. Its failure list also includes incomplete tasks.
