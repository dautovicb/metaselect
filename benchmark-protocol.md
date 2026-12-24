# Base-level benchmark protocol

## 1. Purpose and experimental setup

We compare five classifiers on the same tasks to learn which algorithms work well on which datasets. For each task in `dataset_summary.csv`, train each candidate once using the existing saved 80/20 train/test split and the fixed settings below. Use the saved row positions even when the collector used its shuffle fallback. There is no hyperparameter tuning or cross-validation at this stage.

## 2. Preprocessing

**Fit all preprocessing exclusively on training rows.** Apply the learned values and mappings to the test rows. Start fresh for each candidate, using only the original predictor columns.

| Algorithm | Fill missing numbers | One-hot encode categories, including missing values | Scale numbers |
| --- | --- | --- | --- |
| Logistic Regression | Yes | Yes | Yes |
| KNN | Yes | Yes | Yes |
| Decision Tree | Yes | Yes | No |
| Random Forest | Yes | Yes | No |
| XGBoost | Yes | Yes | No |

- **Numerical features.** Use numeric columns except booleans and columns marked categorical in the dataset summary. Replace missing or infinite values with the column’s training median. Use zero if the entire training column is missing. For Logistic Regression and KNN, subtract the training mean and divide by the training population standard deviation after imputation. Use a divisor of one for constant columns.
- **Categorical features.** Treat all remaining columns as categorical. Represent missing values with a distinct token (`M`, prefixing real values with `V`). Create one unscaled indicator per category observed in training. A category first seen at test time gives all zeros for that feature, including a missing value first seen at test time.
- **Matrix format.** Keep dense float64 inputs for this benchmark, with numerical features first and source order preserved within each group. A feature with many categories can create thousands of mostly zero columns. Sparse storage could save memory, but XGBoost can interpret omitted entries as missing values. Keep the representation fixed across runs and record memory failures. Evaluate sparse inputs as a separate experiment.
- **Target labels.** Fit a label encoder on observed training classes, map them to consecutive integers starting at zero, and keep the mapping to decode predictions. Use all predictors without feature selection, class balancing, sample weights or resampling.

## 3. Candidate algorithms and configurations

Use scikit-learn for the first four classifiers and XGBoost’s `XGBClassifier` for the fifth. Use library defaults for unlisted parameters. Set `random_state=42` for every estimator that accepts it. KNN is deterministic and has no seed parameter.

| Candidate | Fixed settings | Interpretation |
| --- | --- | --- |
| Logistic Regression | `solver=lbfgs, C=1.0, l1_ratio=0, fit_intercept=True, max_iter=1000, tol=0.0001, class_weight=None` | L2 regularization limits large coefficients. The solver has up to 1,000 iterations. |
| KNN | `n_neighbors=5, weights=uniform, algorithm=brute, metric=euclidean, n_jobs=1` | The five closest training rows vote equally. Keep five even on small datasets. |
| Decision Tree | `criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None` | Each split considers all features and seeks purer class groups. Depth is unrestricted. |
| Random Forest | `n_estimators=100, criterion=gini, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=sqrt, bootstrap=True, class_weight=None, n_jobs=1` | Train 100 trees on samples drawn with replacement. Each split considers a random subset of features. |
| XGBoost | `booster=gbtree, device=cpu, tree_method=hist, n_estimators=100, learning_rate=0.1, max_depth=6, min_child_weight=1, subsample=1, colsample_bytree=1, gamma=0, reg_alpha=0, reg_lambda=1, n_jobs=1` | Use 100 boosting rounds, with trees up to six levels deep and a learning rate of 0.1. Each round uses all rows and features. |

For binary XGBoost use `objective=binary:logistic, eval_metric=logloss`. For K training classes with K > 2 use `objective=multi:softprob, num_class=K, eval_metric=mlogloss`. Fit without an evaluation set, early stopping or calibration. Score hard class predictions for all five algorithms.

## 4. Training and evaluation pipeline

1. **Load and check the data.** Work in ascending task ID, then in the table order above. Match the OpenML dataset ID, version, target, dimensions and reported checksum (when available) to the summary. Read its saved split file and check the IDs, split settings and row counts. Select features and labels by saved position in saved order. Both partitions must be nonempty and together cover each source row exactly once. Reject missing targets, fewer than two training classes, or a test label unseen in training.
2. **Train.** Measure wall-clock seconds from fitting the target encoder through completion of the model fit. Include training label encoding, learning and applying feature preprocessing, and assembling the training matrix.
3. **Predict.** Time the transformation of the full test set, assembly of its matrix, one call to `predict`, and decoding predictions to original labels. Use a monotonic clock for both timers. Exclude setup, loading, split selection, scoring and writing results. Use no warm-ups, repeats or cached transformations.
4. **Score and save.** Require one valid prediction per test row. The primary metric is **macro-F1**, the unweighted mean of the F1 scores for *all observed training classes*. Use `f1_score` with `labels=encoder.classes_`, `average="macro"` and `zero_division=0`. Save the unrounded score and the test count for each class before moving to the next candidate.

For example, suppose training contains A, B and C, but the test set contains only A and B. If every test prediction is correct, A and B each score 1. C has no true or predicted examples, so its F1 is undefined and we assign it 0. Macro-F1 is (1 + 1 + 0) / 3 = 2/3. Record C as absent. If the model predicts C, its F1 is still zero because none of those predictions can be correct.

## 5. Training environment

Use a standard Google Colab CPU runtime with GPU acceleration off. Run one dataset–algorithm pair at a time, with one computational thread for the estimator and its numerical libraries. Set Python and NumPy random seeds and the Python hash seed to 42. Use the runtime’s available memory.

During task preparation, count the output columns using numeric predictors and
the distinct training tokens for each categorical predictor, including the
missing token when observed. One dense float64 training matrix needs at least
`8 × training rows × output columns` bytes. Compare this with system RAM,
Linux available memory and remaining cgroup v2 capacity where reported, taking
the minimum. If the matrix alone exceeds that budget, record `memory_limit` at
`memory_preflight` for each pending candidate with the dimensions and byte
counts. This lower bound excludes intermediate copies and estimator memory.
A passing check cannot guarantee that fitting will finish.

The initial timeout is **30 minutes per pair**, from starting the pair with locally available data through returning its score. This includes setup, local reads, training, prediction and scoring. Stop a pair that reaches the deadline. Save each result immediately in persistent storage. On resume, skip pairs with a saved outcome, including failures. Rerun a pair interrupted before any outcome was saved.

**Changes from the previous protocol.** Colab’s available RAM replaces the fixed 8 GiB limit so the benchmark can run on a standard university project setup. Use versions specified in the repository’s `requirements.txt`. XGBoost has no pin there, so record the installed version and keep it fixed within a batch. Record hardware for each session because timings from different CPUs or runtimes may not be directly comparable.

## 6. Failure handling

Record `ok` for a completed, valid run. Keep warnings, including convergence warnings. For a failure, record the stage, reason and elapsed time, leave macro-F1 and both phase timings empty, and continue without changing settings or retrying a recorded failure.

| Status | When to use it |
| --- | --- |
| timeout | The pair reaches the 30-minute deadline. |
| memory_limit | The preflight rules out a dense fit, an allocation fails or the runtime reports an out-of-memory termination. |
| invalid_input | The data or saved split is unavailable or fails validation. Record a row for each affected candidate. |
| error | Another error prevents a valid result, including a failed fit, invalid prediction or nonfinite score. |

Only successful runs supply scores for meta-learning. A failed run has no measured F1. Use only splits with five successful candidates for five-way winner, ranking and regret comparisons. Report failure counts by algorithm and status, and how many splits those comparisons exclude.

## 7. Results and reproducibility

Keep two readable files per batch in a persistent directory:

- **results.csv** — One row per task, split and candidate. Record OpenML task ID, dataset ID and version, split ID and split file, algorithm, configuration name, session ID, split and model seeds (model seed empty for KNN), macro-F1, training seconds, prediction seconds, total elapsed seconds, status, warnings and failure details. Include ordered training labels, test counts and absent test classes as JSON lists.
- **metadata.json** — Identify the source collection and protocol revision. Save the resolved estimator settings, including library defaults and class-dependent XGBoost settings, under the configuration names used in the CSV. Record preprocessing, matrix format, seeds, thread count and timeout. For each session, record CPU model, available RAM, OS, Python and actual package versions, including scikit-learn, XGBoost, NumPy, pandas, SciPy and OpenML.

Keep the collection summary, split files and collection failure log with their original collection. Join scores to meta-features by task ID and split ID within that collection. Start a new batch if the protocol, software versions or configurations change.
