# Historical benchmark evidence

These files preserve the original collection decisions and the first two grouped evaluations. Use the [expanded baseline](../baseline/README.md) for the current benchmark. The earlier populations overlap with it, so adding their counts would double-count tasks.

| Snapshot | Fold assignment | Held-out choices | Aggregate metrics |
|---|---|---|---|
| Pilot · 10 tasks, 6 families | [Folds](pilot/folds.csv) | [50 choices](pilot/per_split.csv) | [Summary](pilot/summary.csv) |
| CC18 · 72 tasks, 59 families | [Folds](cc18/folds.csv) | [350 choices on 70 complete tasks](cc18/per_split.csv) | [Summary](cc18/summary.csv) |

The [collection ledger](collection.csv) preserves the original decisions for all 195 source IDs. For a duplicate, `canonical_task_id` identifies the retained task. For a retained task, `split_sha256` can be checked against the [published split hashes](../../data/splits.csv).

The CSVs come from the original project's `data/tabzilla/decisions.csv` and `reports/meta-evaluation/pilot` and `full` directories. The archived expanded and supervised summaries match the published [baseline](../baseline/summary.csv) and [supervised](../supervised/summary.csv) files byte for byte. The historical snapshots preserve their own family definitions and fold assignments. Running the current commands regenerates the expanded evaluation only.

See the [experiment history](../../docs/experiments.md) for verification checks and comparisons across stages.
