# OpenML-CC18 benchmark

We saved all **360 outcomes** across 72 tasks and 59 groups. The [table](../data/processed/meta_dataset.csv)
has **358 scores** for training. All five models finished on **70 tasks in 57 groups**.

## Scores and time

Higher macro-F1 is better. Scores and wins cover the same 70 tasks, with equal
weight per task. The middle 50% runs from the 25th to the 75th percentile.
Three tasks had ties for first place. Each winner gets a win, giving 73 wins in total.

| Model | Mean F1 | Median F1 | Middle 50% | Wins | Timeouts | Mean seconds per attempt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.8211 | 0.8693 | 0.7228–0.9558 | 27 | 2 | 72.20 |
| Random Forest | 0.8097 | 0.8791 | 0.6924–0.9522 | 24 | 0 | 14.60 |
| KNN | 0.7720 | 0.8114 | 0.6352–0.9135 | 4 | 0 | 9.71 |
| Decision Tree | 0.7623 | 0.7951 | 0.6526–0.8934 | 2 | 0 | 9.46 |
| Logistic Regression | 0.7619 | 0.7862 | 0.6255–0.9400 | 16 | 0 | 23.10 |

Times cover all 72 attempts per model, including worker startup and timeouts.
XGBoost had the highest average score. Random Forest had the highest median and
finished every task. On MNIST, Random Forest scored 0.9669 in 64 seconds and
XGBoost scored 0.9666 in 494 seconds.

## Checks and limits

- XGBoost reached 30 minutes during fitting on Devnagari-Script (167121) and CIFAR-10 (167124).
  Both rows keep the reason and elapsed time. Scores and phase times are blank.
  Logistic Regression reached 1,000 iterations on CIFAR-10. Its valid score carries a warning.
- All 358 successful runs had valid timings. We matched 844,425 predictions to
  the saved test positions and reproduced every score exactly. Resuming left
  the results file unchanged. We found no duplicate runs or unmatched rows.
- Eight tasks have no numeric columns, so skewness and correlation are blank.
  Task 125920 has one numeric column, so only correlation is blank. These 17 gaps
  repeat across five models, giving 85 empty feature cells. Keep them blank until training.
- Use the 14 training features and algorithm name to predict macro-F1. Keep related
  tasks together by `dataset_group_id` during evaluation. One holdout per task
  cannot establish how well a future recommender will work on new datasets.

## Reproduce

We used the [Colab CPU setup](../notebooks/benchmark_colab.ipynb) at `bff7a38`
with one thread, seed 42, the saved 80/20 splits and default settings.
Both runs used an Intel Xeon at 2.20 GHz, 12.67 GiB RAM, Python 3.13.9,
scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.0 and NumPy 2.5.4.

The [pilot](pilot-report.md) suggested 28 minutes at the same pace. We reused its
50 rows after matching batch `21eb0de2b86915ff1b81` and checking the original
predictions. The remaining 310 attempts took 2 h 38 min 21 s in one Colab session.
CIFAR-10 and Devnagari-Script alone took about 98 minutes.

Run the first command twice in Colab to train and check resume. The last command
rebuilds the table locally from the [results](cc18/results.csv) and [settings](cc18/metadata.json).

```bash
python -m src.benchmark --all --output /content/drive/MyDrive/metaselect-results
python -m src.meta_dataset reports/cc18
```

The run saved each new result in the private Colab notebook output. The private
university Drive archive `metaselect-cc18-21eb0de2b86915ff1b81.zip` holds the
complete batch, including `predictions/<run_id>.json`. Extract it under
`data/benchmarks/` and use the notebook's score check on that batch.
