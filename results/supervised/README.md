# Do target relationships improve recommendations?

## Findings

Mutual information gave XGBRegressor the lowest mean regret (0.01690,
down from 0.02172) and reduced pooled macro-F1 prediction error from 0.17242
to 0.12776. Against Most Frequent (0.02733 regret), this saved 0.01042
macro-F1 per family on average, with a paired 95% interval of [0.00154, 0.02115].

Fisher scores gave XGBRanker the highest top-1 rate (50.12%, up from 43.67%).
Its regret fell from 0.02104 to 0.01949. The interval for improvement over
Most Frequent included zero, as did every comparison against the same
recommender with the original features. Combining the two groups did not
improve on the best individual group for either recommender.

The dashboard uses the Fisher ranker for ordering and the mutual information
regressor for score estimates. Testing both on independent families would
help establish whether these differences generalize.

## Experiment

Each recommender uses the original 14 descriptors alone, then adds four mutual
information summaries, two Fisher summaries, or all six. We reuse the
[baseline folds](../baseline/folds.csv), hyperparameters and measured scores.
The new descriptors use only the verified training partition of each task.
The held-out rows used to score candidate algorithms never enter extraction.

- **Mutual information** measures the dependence between one predictor and
  the target in bits. We use empirical frequencies, keeping up to ten distinct
  numeric values as separate categories and binning higher-cardinality numeric
  columns at training deciles. Tied cut points collapse. We pool singleton
  categorical levels and give missing values a separate category. The four
  summaries are the mean, maximum, population standard deviation and mean
  divided by target entropy. Small datasets and high cardinality can inflate
  empirical estimates.
- **Fisher separation** measures the fraction of numeric variation explained by
  class means. For between-class and within-class sums of squares B and W we
  use B/(B+W), the bounded transform of B/W. This gives 1 for perfect separation
  by distinct constant class values and 0 for a constant column. Class counts
  weight the means. We report the mean and maximum across numeric columns.

Nonfinite numeric entries count as missing for information and are omitted
from Fisher scores. Entirely missing numeric columns are skipped. Undefined
summaries remain blank for fold-specific imputation. Fisher scores are
unavailable on 21 of 168 tasks. Both families describe
individual predictors and can miss interactions.

## Reproduce

Run `python -m src.meta_evaluation.supervised` to evaluate the saved
[features](../../data/supervised_features.csv). Add `--extract` to rebuild them from OpenML using
the project cache. Missing split files are reconstructed and checked against
the original checksums. The command updates [summary.csv](summary.csv) using the existing benchmark scores.
With `--extract`, it also replaces the saved features.

[Summary](summary.csv) weights each of the 137 complete dataset families
equally for ranking metrics. Pooled macro-F1 prediction MAE covers all 823
measured candidates. Positive regret saved means an improvement over the
same recommender with 14 features. The `saved_vs_most_frequent` and
`mf_ci_*` columns compare with the [published baseline](../baseline/per_split.csv). The intervals use 5,000 paired family
bootstrap draws with seed 42, conditional on the saved folds. Comparisons
are exploratory and use no adjustment for multiple variants.
