# From OpenML tasks to the published benchmark

An OpenML task identifies a prediction problem. Multiple tasks can reuse observations, describe related samples or change the target. We tracked both task identity and dataset family to reduce the risk of evaluating on a close relative of a training dataset.

## Selection

We started with all 72 classification tasks from OpenML-CC18. For the extension we used the [pinned TabZilla revision](https://github.com/naszilla/tabzilla/tree/dd2f32cee8c404b30f61efa55577572c6680ab99/TabZilla). The 194 IDs from the easy import list plus task 3021 from the preprocessing code give 195 distinct IDs. We used the wider pool to study algorithm selection across varied tasks, including easier ones.

| Decision in the [collection ledger](../results/history/collection.csv) | Count | Reason |
|---|---:|---|
| Reused | 72 | Existing CC18 tasks retained their holdouts |
| Excluded | 19 | Regression targets outside the project scope |
| Duplicate | 6 | Equivalent prediction problems |
| Excluded | 2 | Training partition lacked at least one class |
| Added | 96 | Additional eligible classification tasks |

CC18 took priority, followed by ascending task ID. The audit checked dataset IDs and nonempty checksums. For matching shapes it compared sorted hashes of labeled rows, preserving multiplicity while ignoring row order. Manual review caught other representations, including one-hot and original versions of the same car data (146192 and 146821). Recoding or subsetting can evade automated checks.

The [inventory](../data/benchmark_inventory.csv) records a group ID and rationale for each retained task. Related tasks such as variants of MNIST and forest cover stay in the same evaluation fold. Family assignments reflect the available provenance and cannot guarantee independence.

## Split validation

The 168 retained tasks include 90 binary and 78 multiclass problems. We used a seeded 80/20 split and checked that partitions were disjoint, covered the rows and retained every class in training. Stratification worked for 166 tasks. Solar Flare (2068) and fl2000 (3566) passed with the unstratified fallback. Audiology (7) and primary-tumor (146032) failed class coverage and were excluded. The original Sick (3021) numeric declaration warning remains documented in the inventory.

The [split ledger](../data/splits.csv) records the expected hash for each partition. The [benchmark runner](../src/benchmark/) verifies reconstructed splits so all classifiers see the same observations. Collection success only establishes that we can prepare a task.

## Benchmark coverage

| Collection | Tasks | Attempts | Valid scores | Complete tasks |
|---|---:|---:|---:|---:|
| CC18 | 72 | 360 | 358 | 70 |
| TabZilla additions | 96 | 480 | 465 | 90 |
| Combined | 168 | 840 | 823 | 160 |

Six tasks yielded partial results and two yielded none. The [failure records](../results/baseline/exclusions.csv) include ten memory limits, six timeouts and one other error. Failed rows remain in the [meta-dataset](../data/meta_dataset.csv) with blank scores. See the [evaluation protocol](evaluation-protocol.md) for how each model handles them.
