# Ten-dataset pilot

All 50 runs finished. There were no failures or warnings. All ten splits had
scores for all five models. We checked all 36,000 predictions against the saved
test positions and reproduced every score exactly. Resuming left the results unchanged.

## What we learned

XGBoost had the highest average score. Logistic Regression came first on four
datasets, more than any other model. On the chess dataset, Decision Tree won.
On the letter dataset, Random Forest won.

Each dataset counts once in these averages. Higher macro-F1 is better.
Times are seconds per run. Total time includes starting the worker and scoring.

| Model | Mean macro-F1 | Train | Predict | Total |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.8236 | 3.922 | 0.067 | 6.276 |
| KNN | 0.8185 | 0.069 | 0.088 | 2.716 |
| Random Forest | 0.8183 | 0.905 | 0.039 | 3.447 |
| Logistic Regression | 0.8102 | 0.209 | 0.012 | 2.455 |
| Decision Tree | 0.7490 | 0.121 | 0.011 | 2.630 |

**These ten datasets cover just six groups.** Five describe the same handwritten
digits in different ways. They account for half the average. This pilot is too
small to tell us which model will work best on new data.

## How to use the table

Each [row](../data/processed/meta_dataset.csv) pairs one model with the 14 features
of its training split. Use those features and the model name to predict `macro_f1`.
IDs, names, settings and times stay out of the inputs. Keep each `dataset_group_id`
together when splitting the table for evaluation.

Only the chess dataset lacks two features. It has no numeric columns, so skewness
and correlation are blank on all five rows. Failed runs also stay in the table.
Only rows with `status == "ok"` supply scores. Compare all five models only on
splits where all five succeeded.

## Planning the full run

The five models took 175 seconds in total. Including downloads and setup, the
benchmark took 231 seconds on a Colab CPU. At that pace, 72 datasets would take
about 28 minutes. Larger datasets can take much longer. Time CIFAR-10 and
Devnagari-Script early, then update the estimate. Keep the 30-minute limit per
model and resume from saved results.

## Repeat the pilot

Use the [Colab notebook](../notebooks/benchmark_colab.ipynb) with revision
`1d5986c`, all five models and the default settings. Set
`tasks = [3, 6, 11, 12, 14, 15, 16, 18, 22, 23]`. Run the score check.
The pilot used one CPU thread and the saved 80/20 splits. We saved each result
on the Colab runtime and copied the batch to Drive after the run. For the full
run, save directly to Drive so a runtime reset cannot erase progress.

To rebuild the table from the [results](pilot/results.csv) and
[settings](pilot/metadata.json), run `python -m src.meta_dataset reports/pilot`.
The separate batch archive holds the prediction files referenced in the results.
