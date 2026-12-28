# Pairwise voting and classifier portfolios

**Weighting improved average regret in all three comparisons.** With mutual information, the weighted forests picked a winner slightly more often than XGBRegressor, but the regressor lost less macro-F1 on average. The differences are small relative to the uncertainty across dataset families.

## How often does the recommendation work?

Lower regret is better. Top-1 counts a recommendation as correct if it matches the highest measured macro-F1, including ties. Each of the 137 dataset families has equal weight.

| Features | Unweighted regret | Weighted regret | Weighted top-1 | 95% interval for regret saved by weighting |
|---|---:|---:|---:|---:|
| Rows and predictors | 0.03247 | 0.02488 | 41.12% | −0.00002 to +0.01769 |
| Original 14 | 0.02156 | 0.01820 | 43.19% | −0.00060 to +0.00802 |
| Original 14 and four mutual information summaries | 0.01931 | 0.01771 | 48.30% | −0.00406 to +0.00679 |

XGBRegressor with mutual information achieved 0.01690 regret and 47.93% top-1. The weighted model with the same features saved −0.00080 regret relative to the regressor (95% interval −0.00609 to +0.00330). All three intervals for weighting include zero. We used 5,000 paired bootstrap samples of families with seed 42. These exploratory intervals condition on the saved folds and do not adjust for multiple comparisons.

The [summary](summary.csv) includes two versions of the fraction of the gap closed, computed as one minus the method's regret divided by the reference regret. A perfect oracle has zero regret.

- `gap_closed` uses Random Forest, the best fixed classifier chosen retrospectively over all complete tasks (0.02582). The weighted model with mutual information closed 31.4% of this gap.
- `cv_gap_closed` uses the best fixed classifier chosen separately on each training fold (0.02758). The same model closed 35.8% of this gap.

See [paired comparisons](comparisons.csv) and [individual recommendations](per_split.csv).

## Which algorithms are overlooked?

The weighted model with mutual information chose Random Forest or XGBoost on 154 of 160 tasks. The table counts tasks directly. A unique win requires strictly beating every alternative.

| Classifier | Recommended | Unique wins | Unique wins recovered | Oracle regret if removed |
|---|---:|---:|---:|---:|
| Logistic Regression | 3 | 24 | 0 | 0.00254 |
| KNN | 0 | 14 | 0 | 0.00129 |
| Decision Tree | 3 | 9 | 1 | 0.00281 |
| Random Forest | 85 | 40 | 24 | 0.00748 |
| XGBoost | 69 | 52 | 35 | 0.00631 |

Removing Random Forest lost the most achievable macro-F1, even though XGBoost won more tasks outright. Removing a classifier here means taking the best measured score among the remaining four. We kept all five candidates when training the recommenders. See [winner recall](winner_recall.csv) and [all 31 subsets](portfolios.csv).

## What could a shortlist achieve?

For each size we picked the subset with the smallest mean task regret on the four training folds. On each held-out task we then took the best measured score inside that subset. This second step uses test outcomes, so it measures the potential of a shortlist. A real system still needs a way to choose among its members.

| Shortlist size | Tasks containing a winner | Family-weighted oracle regret |
|---:|---:|---:|
| 1 | 50 / 160 | 0.02758 |
| 2 | 112 / 160 | 0.00790 |
| 3 | 129 / 160 | 0.00537 |
| 4 | 141 / 160 | 0.00374 |
| 5 | 160 / 160 | 0.00000 |

Every fold picked Random Forest and XGBoost for the two-classifier portfolio. A useful next experiment is to choose between those two using validation inside the training partition and measure the extra training cost. See [fold choices](fold_choices.csv) and [coverage](coverage.csv).

## Reproduce

Run `python -m src.meta_evaluation.pairwise` from the project root. The experiment uses the five saved family folds and the same 160 complete tasks for evaluation. Pairwise forests learn from complete tasks only. The existing regressor also learns from measured scores on partial training tasks.

For each of ten classifier pairs we fit a random forest with 100 trees, maximum depth three and seed 42. Each training task has either unit weight or the absolute difference in the pair's macro-F1 scores. We omit exact training ties. A pair with no decisive examples splits its vote. Otherwise the predicted winner gets one vote. The benchmark order breaks ties in total votes. Imputation and scaling use only the training folds.

The experiment adapts the policy comparisons in [Auto-Sklearn 2.0](https://www.jmlr.org/papers/volume23/21-0992/21-0992.pdf#page=19) to classifiers and the reference points in [ASlib](https://arxiv.org/pdf/1506.02465#page=21) to macro-F1 regret.
