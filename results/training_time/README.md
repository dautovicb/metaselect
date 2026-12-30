# Predicting classifier fit time

Across 823 successful runs, XGBRegressor estimated **71.9% of fit times within a factor of two**. A baseline that always predicted the classifier's median time from the training folds reached 33.4%.

| Method | Median error factor | Within 2× | Mean absolute error | Mean absolute error in time saved |
|---|---:|---:|---:|---:|
| XGBRegressor | 1.44× | 71.9% | 11.16 s | 5.85 percentage points |
| Per-classifier median | 2.77× | 33.4% | 15.25 s | 8.72 percentage points |

## Evaluation

We used the five published folds, keeping dataset families together. Each held-out prediction uses the 14 descriptors of the dataset's training partition and a one-hot classifier identifier. Each fold fits imputation, scaling and the regressor on the other four folds. The regressor uses the existing [regression settings](../../src/meta_evaluation/regression.py) and learns the natural log of seconds. Exponentiating its prediction gives a typical duration. This reduces the influence of very long fits.

We counted each successful, finite, positive fit once, including successful classifiers from incomplete tasks. The error factor is the larger of predicted divided by measured time and its reciprocal. Predicting half or twice the measured duration gives the same factor of two.

For the 160 complete tasks we also measured how accurately each candidate's estimated time savings matched the observed savings. We computed `100 × (1 − candidate seconds / sum of all five fit times)` separately for predicted and measured times, then averaged the absolute differences across 800 comparisons. The dashboard also supports individual reference classifiers. The table above evaluates only the combined reference.

## Limits

Fit time includes pipeline preprocessing. It excludes startup, scoring and inference, which can be expensive for KNN. Timings depend on hardware and load. The 17 unsuccessful runs are excluded, so these estimates cannot predict timeouts and may understate the cost of difficult tasks. Training all five in the dashboard measures a hypothetical saving from fitting only one. It still incurs all five costs.

Run `python -m src.meta_evaluation.training_time` to regenerate the [held-out predictions](predictions.csv) and [summary](summary.csv).
