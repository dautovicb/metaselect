# Implementation and dashboard guide

## Building the research data

1. The [dataset code](../src/datasets/) loads an OpenML task and reconstructs the partition in the [split ledger](../data/splits.csv). The [pipelines](../src/pipelines/) learn imputation and one-hot encoding on training rows. Logistic regression and KNN also standardize numeric predictors.
2. The [benchmark runner](../src/benchmark/runner.py) schedules each candidate. [Worker execution](../src/benchmark/execution.py) isolates individual runs so a timeout or failure can be recorded. Fit time includes preprocessing. Prediction time is recorded separately.
3. [Meta-dataset construction](../src/meta_dataset.py) joins outcomes to [training descriptors](../data/meta_features.csv) by task and split. Each of the 168 descriptions appears on five candidate rows. The algorithm field distinguishes them. The [published table](../data/meta_dataset.csv) retains failures so coverage can be audited.
4. [Grouped evaluation](../src/meta_evaluation/) combines these rows with family assignments and optional [supervised](../data/supervised_features.csv) or [landmark](../data/landmark_features.csv) features. The [research dashboard code](../src/research.py) reads saved results for analysis. The [evaluation protocol](evaluation-protocol.md) explains when measurements are held out.

## Following an upload

Choose the target and check **Advanced settings** for numeric category codes, ignored fields and a grouping ID. Remove any predictor that only becomes available after the outcome. [Preparation](../src/automl.py) drops rows with missing labels and checks for fields that individually or jointly encode the training target. No automatic check can identify every indirect proxy.

Identical predictor profiles and matching IDs stay together, including chains of matches. Numbers are compared at tree precision and categories use the pipeline's tokens. The split reserves roughly one fifth for assessment. Group sizes can change that fraction. Grouped uploads need at least five independent groups and complete IDs. Neither mode implements a time split.

### Rank and compare

[Validation](../src/validation.py) fits the five candidates on the same three folds, repeated with seeds 17, 43 and 89. Each repeat pools predictions on the excluded folds to calculate one macro-F1 per classifier. The rule drops the repeat furthest from the five per-classifier medians by mean absolute difference. Each card uses the lower of the two remaining scores. Higher scores rank first, with classifier order resolving ties.

The dashboard counts how many times the recommended classifier had the highest validation macro-F1, including exact ties. A count of 3 out of 3 means the choice held up across the three splits. The repeats reuse training rows, so even unanimous agreement cannot establish the probability of winning on new data.

Each fold fits preprocessing on its training rows only. Logistic regression and KNN share the scaled inputs. The three tree models share the unscaled inputs. No learned transforms carry over between folds.

Each repeat uses up to 5,000 training rows, fewer on wide tables, with proportional class sampling. Wide or many-class folds use 25 trees for forests and boosting. The app then fits all five full candidates on the same outer training partition and measures them on the untouched test partition. The 60-second limit per final fit excludes validation. The displayed fit-time savings also exclude all 45 validation fits.

### Estimate only

The fast path fits three models on benchmark history. XGBRanker with Fisher scores supplies the order. XGBRegressor with mutual information supplies card scores, so a lower-ranked candidate can have a higher estimate. Both paths use the same training-time regressor. Each card shows macro-F1 and expected fit time. **Best trade-off** picks the fastest candidate within two percentage points of the first choice's score or higher.

## Try the examples

Use [Titanic](../examples/titanic.csv) for a quick run. For a larger timing demonstration select **MiniBooNE**, keep **All five models in sequence** and click **Rank and compare**. The built-in example contains 130,064 observations and 50 features. The app removes family `openml_41150` from all three meta-models and allows 600 seconds per candidate. This exclusion applies to the built-in example. Uploading a copy of a benchmark dataset does not trigger automatic family matching.

Changing the time reference reuses the measured results. A 3-second fit against a 10-second reference represents 70% less fit time. Hardware, prediction cost and worker startup can change end-to-end runtime substantially.

## Research views

**Recommenders** compares saved methods, tuning diagnostics and learning curves. Teal identifies the fast ranker. **Datasets** shows individual held-out predictions. **Algorithms** counts measured wins, fit times and first choices on complete tasks. Each tied winner receives credit. Its failure list also includes incomplete tasks.
