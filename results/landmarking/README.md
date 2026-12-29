# Landmark features for classifier recommendation

We compared the original 14 descriptors and four mutual-information summaries with the same 18 features plus five landmark scores. All four configurations evaluated the same 160 complete benchmark tasks from 137 families on the five published folds. The regressors retained measured candidate runs from partial tasks during meta-training. The pairwise forests retained their complete-task training rule and weighted each pair by the absolute observed macro-F1 difference. Both fit feature imputation and scaling within the meta-training fold.

## Held-out results

Regret, top-1, top-3, and NDCG are family-weighted. Regret is the difference between the best candidate’s macro-F1 and the selected candidate’s macro-F1.

| Recommender | Features | Regret | Top-1 | Top-3 | NDCG |
|---|---|---:|---:|---:|---:|
| XGBRegressor | Baseline | 0.016905 | 47.93% | 80.17% | 0.99066 |
| XGBRegressor | + landmarks | 0.020484 | 47.69% | 82.85% | 0.99108 |
| Weighted pairwise RF | Baseline | 0.017707 | 48.30% | 81.27% | 0.99179 |
| Weighted pairwise RF | + landmarks | 0.016957 | 47.57% | 83.94% | 0.99215 |

| Recommender | Regret change (after − before) | Relative change | Paired 95% interval |
|---|---:|---:|---:|
| XGBRegressor | +0.003579 | +21.17% | [−0.001052, +0.009779] |
| Weighted pairwise RF | −0.000750 | −4.24% | [−0.003019, +0.000882] |

Intervals use 5,000 paired family bootstrap draws with seed 42. The comparison CSV reports regret *saved* (before minus after).

| Algorithm | XGBRegressor recommendations | XGBRegressor unique-win recall | Pairwise RF recommendations | Pairwise RF unique-win recall |
|---|---:|---|---:|---|
| Logistic Regression | 0 → 0 | 0/24 → 0/24 (0% → 0%) | 3 → 2 | 0/24 → 0/24 (0% → 0%) |
| KNN | 0 → 0 | 0/14 → 0/14 (0% → 0%) | 0 → 0 | 0/14 → 0/14 (0% → 0%) |
| Decision Tree | 1 → 0 | 0/9 → 0/9 (0% → 0%) | 3 → 2 | 1/9 → 1/9 (11.11% → 11.11%) |
| Random Forest | 86 → 90 | 26/40 → 27/40 (65.00% → 67.50%) | 85 → 81 | 24/40 → 23/40 (60.00% → 57.50%) |
| XGBoost | 73 → 70 | 33/52 → 34/52 (63.46% → 65.38%) | 69 → 75 | 35/52 → 36/52 (67.31% → 69.23%) |

The five landmark scores recovered no unique KNN or Logistic Regression wins. Both recommenders improved top-3 and NDCG, while top-1 declined. The pairwise RF had slightly lower regret with landmarking, and the regressor had higher regret. Both paired intervals include zero, so the experiment leaves the direction of either regret change uncertain.

## Extraction coverage and cost

The feature CSV contains exactly one row per published task and split, with only the two identifiers and five feature columns. All 168 checkpoint hashes match the published split ledger, and the features and diagnostics match the checkpoint. The extractor used the original training rows, at most 2,000 per task, with three shared shuffled stratified folds and seed 42. Models were depth-one and depth-three trees, 1-NN with numeric scaling, Gaussian Naive Bayes, and default SVD LDA. Each fold fit its own preprocessing.

Across 168 splits, 18 had missing scores, accounting for 58 of 840 feature values. Seven tasks had fewer than three rows in their smallest training class, leaving all five scores missing. Three tasks exceeded the 256 MiB dense allocation estimate for every model, and eight additional tasks exceeded it for LDA alone. No other failure reasons were recorded. Thirteen of the 160 evaluation tasks had missing landmark values and remained eligible.

| Landmarker | Missing | Total seconds | Mean | Median | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Decision stump | 10 | 35.45 | 0.220 | 0.044 | 0.566 | 11.910 |
| Shallow tree | 10 | 43.70 | 0.271 | 0.053 | 0.784 | 12.140 |
| 1-NN | 10 | 38.36 | 0.238 | 0.071 | 0.640 | 11.691 |
| Gaussian Naive Bayes | 10 | 35.61 | 0.221 | 0.047 | 0.578 | 11.840 |
| LDA | 18 | 111.70 | 0.694 | 0.050 | 4.765 | 10.738 |

Summed task time was **1,651.96 s (27 min 32 s)**, including data loading and split verification across the smoke test and resumed extraction. The in-memory extractor accounted for **273.51 s**, of which **264.82 s** was timed per model. These sums exclude checkpoint and export writes and idle time between sessions. Runtime distributions use the 161 timed attempts per model, including attempts stopped by memory preflight.

The memory guard is an estimate, and missing scores concentrate on rare-class or wide datasets. On capped tasks, the sample can give rare classes more weight than strictly proportional sampling so all classes can appear in each fold. The regret intervals describe uncertainty across the saved dataset families under this protocol.

Run `python -m src.meta_evaluation.landmarking` to reproduce the offline evaluation. See [summary](summary.csv), [paired comparisons](comparisons.csv), [winner recall](winner_recall.csv), [per-split results](per_split.csv), [runtime statistics](extraction_runtime.csv), and [failure details](extraction_failures.csv).
