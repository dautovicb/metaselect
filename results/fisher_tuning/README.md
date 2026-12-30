# XGBRegressor with Fisher scores

**The fixed model had the best top-three coverage of the Fisher regressors.** It included a winner on 137 of 160 tasks, exactly as often as Most Frequent. Each covered nine tasks the other missed. Giving each family equal weight put Fisher ahead by 0.24 percentage points, with a paired 95% interval of −4.74 to +5.11 points. The data leave the direction of that difference uncertain.

| Selection rule | RMSE ↓ | Regret ↓ | Top-1 ↑ | Top-3 ↑ | Macro recall ↑ | Tasks covered | Total fit time saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Most Frequent | — | 0.02733 | 41.85% | 86.50% | — | 137 | 11.88% |
| Fixed Fisher | 0.19355 | 0.02324 | 45.62% | 86.74% | 24.28% | 137 | 24.55% |
| Minimum RMSE | 0.18809 | 0.02343 | 40.88% | 79.93% | 20.88% | 128 | 16.71% |
| Minimum regret | 0.19109 | 0.02063 | 42.94% | 82.73% | 23.31% | 131 | 19.27% |
| Maximum top-1 | 0.20141 | 0.02451 | 44.40% | 83.82% | 22.73% | 133 | 18.39% |
| Maximum top-3 | 0.19781 | 0.02486 | 42.34% | 82.00% | 22.08% | 130 | 19.64% |
| Maximum macro recall | 0.20206 | 0.02740 | 44.04% | 80.29% | 29.71% | 128 | 26.64% |

Tuning for regret improved on the fixed Fisher regressor. The mutual information regressor achieved lower regret (0.01690) when used for selection. The dashboard uses that regressor for score estimates and the Fisher ranker for ordering.

## Which algorithms benefited?

Most Frequent always shortlisted logistic regression, random forest and XGBoost. The fixed Fisher model covered 7 of 14 unique KNN wins and 2 of 9 decision tree wins. It dropped 8 of 24 logistic regression wins and 1 of 40 random forest wins compared with Most Frequent.

For first choices, tuning macro recall recovered 4 of 24 logistic regression wins, 2 of 14 KNN wins (ecoli and shuttle), and 2 of 9 decision tree wins. The fixed model recovered 2, 0 and 0 respectively. The tuned model also lost four random forest wins and four XGBoost wins on net. It recommended KNN ten times.

## What would fitting only three classifiers save?

We summed recorded pipeline fit seconds on the same 160 complete tasks. All five took 7,590.80 seconds, the Most Frequent shortlist 6,689.01 seconds and fixed Fisher 5,727.29 seconds. The difference between shortlists was 961.72 seconds. Three tasks (9890, 146825 and 7593) contributed about 75% of that gap. Fisher was cheaper on 63 tasks, more expensive on seven and tied on 90.

The table reports one minus summed shortlist time divided by summed five-model time. Averaging task savings within each family and then across families gives 18.50% for fixed Fisher and 13.28% for Most Frequent. This is a retrospective estimate for sequential fits. It excludes recommendation, prediction, startup and extra validation. Coverage only asks whether a winner is available among the three. Selecting one without access to test labels would require a separate decision rule.

## Protocol and reproduction

Run `python -m src.meta_evaluation.tuning --fisher --jobs 5`. On **Recommenders → Grid search and training diagnostics**, choose **XGBRegressor + Fisher**. The Shortlists view compares coverage, costs and unique wins by classifier.

The experiment uses the [same grid, fixed settings and nested family folds](../tuning/README.md) with the 14 original descriptors and two Fisher summaries. Each outer training set supplies four inner validation folds. We select separately for each of five objectives from 540 configurations, refit on all outer training families, and evaluate on the excluded families. No outer labels or fit times enter selection. Exact ties prefer fewer trees, then shallower trees, then grid order.

RMSE pools 823 measured runs including partial tasks. Regret, top-1 and top-3 give equal weight to 137 families with complete tasks. Top-3 checks whether any of the three highest predicted scores corresponds to the best observed score, including ties. Predicted ties follow the benchmark order. Macro recall averages the five classifiers' unique-win recalls for first choices. The prior uses the most frequent winners on complete training tasks within each outer fold. The intervals use 5,000 paired family bootstrap draws with seed 42 conditional on these folds. Comparisons are exploratory.

See [summary](summary.csv), [inner scores](inner_scores.csv), [selected settings](selected.csv), [curves](curves.csv), [predictions](predictions.csv), [per-task results](per_split.csv), [winner recall](winner_recall.csv), [shortlists](shortlists.csv), [shortlist coverage and time](shortlist_summary.csv) and [shortlist recall](shortlist_recall.csv).
