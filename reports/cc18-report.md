# OpenML-CC18 benchmark

We ran five models on 72 tasks in 59 groups. The [table](../data/processed/meta_dataset.csv)
has **360 attempts and 358 scores**. XGBoost had the highest average score.
Random Forest finished every task and had the highest median score.

## Why two scores are blank

Each model had 30 minutes per task. XGBoost was still training when time ran
out on these two tasks. Both used one CPU thread.

| Task | Training rows | Inputs per row | Possible answers |
| --- | ---: | ---: | ---: |
| Devnagari-Script (167121) | 73,600 | 1,024 | 46 |
| CIFAR-10 (167124) | 48,000 | 3,072 | 10 |

Both tasks had a lot of data to process. The logs tell us when training stopped
but do not show which step took the most time. We saved the reason and total
time. A zero would mean we measured a score, so we left both scores blank.

The other four models finished both tasks. We can use all **358 scores** to
train the recommender. To compare the five models fairly, we use the same
**70 tasks in 57 groups** where all five finished.

## Scores and time

Higher macro-F1 is better. Each task counts once. Three tasks had a tie for
first place. Each tied model gets a win, so there are 73 wins in total.
The middle 50% shows the range between the 25th and 75th percentiles.

| Model | Mean F1 | Median F1 | Middle 50% | Wins | Timeouts | Mean seconds per attempt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.8211 | 0.8693 | 0.7228–0.9558 | 27 | 2 | 72.20 |
| Random Forest | 0.8097 | 0.8791 | 0.6924–0.9522 | 24 | 0 | 14.60 |
| KNN | 0.7720 | 0.8114 | 0.6352–0.9135 | 4 | 0 | 9.71 |
| Decision Tree | 0.7623 | 0.7951 | 0.6526–0.8934 | 2 | 0 | 9.46 |
| Logistic Regression | 0.7619 | 0.7862 | 0.6255–0.9400 | 16 | 0 | 23.10 |

Times include all 72 attempts per model, including startup and timeouts.
On MNIST, Random Forest scored 0.9669 in 64 seconds and XGBoost scored
0.9666 in 494 seconds.

## Checks and limits

- We checked all 844,425 predictions against the saved test rows. All 358 scores
  matched exactly. Every finished run had valid times. Resuming the run left
  the results unchanged. Every model had one result per task.
- Logistic Regression reached its limit of 1,000 steps on CIFAR-10. It still
  made predictions, so we kept its score and the warning.
- Eight tasks have no numeric columns, so skewness and correlation are blank.
  Task 125920 has one numeric column, so only correlation is blank. These 17 gaps
  repeat across five models. Leave the 85 cells blank until training.
- Use the 14 facts about the training data and the model name to predict
  `macro_f1`. Keep related tasks together by `dataset_group_id` when testing.
  We used one split per task. We still need to test the recommender on new data.

## Reproduce

We used the [Colab CPU setup](../notebooks/benchmark_colab.ipynb) at `bff7a38`
with one thread, seed 42, the saved 80/20 splits and default settings.
Both runs used an Intel Xeon at 2.20 GHz, 12.67 GiB RAM, Python 3.13.9,
scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.0 and NumPy 2.5.4.

The [pilot](pilot-report.md) suggested 28 minutes at the same pace. We reused its
50 rows after matching batch `21eb0de2b86915ff1b81` and checking the original
predictions. The remaining 310 attempts took 2 h 38 min 21 s in one Colab session.
CIFAR-10 and Devnagari-Script alone took about 98 minutes.

Run the first command in Colab. Run it again to check that it skips saved runs.
The second command rebuilds the table locally from the saved [results](cc18/results.csv)
and [settings](cc18/metadata.json).

```bash
python -m src.benchmark --all --output /content/drive/MyDrive/metaselect-results
python -m src.meta_dataset reports/cc18
```

The private university Drive archive `metaselect-cc18-21eb0de2b86915ff1b81.zip` holds the
complete batch, including `predictions/<run_id>.json`. Extract it under
`data/benchmarks/` and use the notebook's score check on that batch.
