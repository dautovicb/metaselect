# Single-dataset verification · OpenML task 3

**Passed in Colab.** All five pipelines completed on kr-vs-kp (version 1, target `class`). Fresh training reproduced all 3,200 predictions and all five macro-F1 scores within an absolute tolerance of `1e-12` and zero relative tolerance. Resuming preserved exactly five observations.

## Reproduce the experiment

Use [the Colab notebook](../notebooks/benchmark_colab.ipynb) at commit `f4c0e9b32bbb0ebbc89c3788ce1181c3a123f719` with task 3, all five algorithms and empty overrides. The notebook specifies Python 3.13.9 and XGBoost 3.4.1. The runner uses one numerical thread and seed 42 where applicable.

The equivalent commands from the project root with the notebook environment active are

```bash
drive=/content/drive/MyDrive
python -m src.benchmark --task 3 --cache-dir "$drive/metaselect-openml" --output "$drive/metaselect-results"
# Resume the completed batch
python -m src.benchmark --task 3 --cache-dir "$drive/metaselect-openml" --output "$drive/metaselect-results"
# Train again in a fresh output directory
python -m src.benchmark --task 3 --cache-dir "$drive/metaselect-openml" --output "$drive/metaselect-reproducibility"
```

Both Drive output directories contain batch `21eb0de2b86915ff1b81`. Each batch stores scores and timings in `results.csv`, configurations and software versions in `metadata.json`, and ordered test positions, labels and predictions in `predictions/<run_id>.json`.

## Colab results

Scores are shown to 12 decimal places. Timings are from the first run and may vary.

| Algorithm | Original macro-F1 | Repeat macro-F1 | Matching predictions | Fit (s) | Predict (s) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.962447191363 | 0.962447191363 | 640/640 | 0.140051 | 0.040494 |
| KNN | 0.956126176416 | 0.956126176416 | 640/640 | 0.098041 | 0.045655 |
| Decision tree | 0.996869834003 | 0.996869834003 | 640/640 | 0.101954 | 0.027847 |
| Random forest | 0.985912427147 | 0.985912427147 | 640/640 | 0.289825 | 0.041791 |
| XGBoost | 0.993739668007 | 0.993739668007 | 640/640 | 0.160008 | 0.030154 |

- **Score verification.** The notebook matched each original prediction file to its run ID and the ordered positions in [the saved split](../data/processed/splits/task_3.json). Recomputing macro-F1 from saved labels and predictions with all training classes and `zero_division=0` reproduced each recorded score exactly.
- **Resume.** The runner skipped all completed pairs. Comparing the results before and after showed the same five run IDs, scores and timings, with zero duplicate task, split, algorithm and configuration combinations.
- **Fresh training.** Each algorithm received a new run ID with the same configuration, task and split. Ordered test positions, true labels and predictions matched exactly across runs.

## Independent local checks

- **Data flow.** Reloading task 3 and restoring `holdout_0` yielded 2,556 training rows and 640 test rows with no overlap. Together they covered all 3,196 source rows. Recomputing all 14 meta-features from the training rows matched the [saved feature row](../data/processed/meta_features.csv) for the same task and split, allowing CSV rounding (`rtol=1e-10`, `atol=1e-12`) and matching undefined statistics.
- **Preprocessing.** The [worker](../src/benchmark/worker.py) passes only training rows to pipeline fitting. All five cases passed `python -m pytest -q tests/test_pipelines.py -k transform_uses_only_training`, which checks training statistics and categories with synthetic held-out values.
- **Environment sensitivity.** A separate macOS arm64 run with Python 3.14.7 matched all saved local test positions and targets to the source and reproduced all five local scores from predictions. Four scores agreed with Colab to the displayed precision. Random forest scored 0.987479336014 in two fresh local fits with identical predictions. The cause of the difference from Colab is unresolved. The repeatability result applies within the tested Colab environment.
