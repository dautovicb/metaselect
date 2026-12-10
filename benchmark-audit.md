# Benchmark Dataset Audit

## 1. Dataset Collection

All 72 tasks from the OpenML-CC18 benchmark suite were successfully collected. No collection failures were recorded.

## 2. Partition Validity

All 72 tasks passed the structural partition validation. No overlapping indices, duplicate indices, incomplete row coverage or partition size mismatches were detected.

## 3. Class Distribution

The training class distributions were inspected using the imbalance ratio.

| Imbalance level | Number of tasks |
|---|---:|
| Low (ratio < 3) | 49 |
| Moderate (3 ≤ ratio < 10) | 16 |
| High (ratio ≥ 10) | 7 |

The following datasets were flagged as highly imbalanced:

- sick
- pc1
- ozone-level-8hr
- steel-plates-fault
- climate-model-simulation-crashes
- wilt
- car

Class imbalance is recorded as an audit finding rather than an automatic exclusion criterion.

## 4. Feature Types and Categorical Declarations

| Feature type | Number of tasks |
|---|---:|
| Numeric | 49 |
| Mixed | 15 |
| Non-numeric | 8 |

Categorical declarations were compared with the numeric ratios calculated using the project's existing column handling rules. Of the 72 tasks, 71 showed consistent counts and one was flagged for further investigation.

### 4.1. Investigation of the sick Dataset

- OpenML dataset ID: 38
- Task ID: 3021
- Total features: 29
- Declared categorical features: 22
- Effective numeric features: 6
- Expected numeric ratio: 7/29
- Observed numeric ratio: 6/29

The discrepancy was traced to the TBG feature. This feature is not declared categorical by OpenML but is loaded with the pandas object dtype.

Inspection confirmed that all 3,772 values in this feature are missing. The existing column handling logic therefore treats TBG as categorical rather than numeric.

The discrepancy is retained as an audit finding. No changes were made to the original dataset or the existing feature extraction logic. The dataset is not excluded solely on the basis of this finding, although compatibility with the evaluation pipelines still needs to be confirmed.