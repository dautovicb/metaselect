# Benchmark Dataset Audit

## 1. Dataset Collection

All 72 tasks from the OpenML-CC18 benchmark suite were successfully collected. No collection failures were recorded.

## 2. Partition Validity

All 72 tasks passed the structural partition validation. No overlapping indices, duplicate indices, incomplete row coverage or partition size mismatches were detected.

## 3. Class Distribution

The training class distributions were inspected using the imbalance ratio.

| Imbalance level | Number of tasks |
|---|---:|
| Low (1 ≤ ratio < 3) | 49 |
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
Ratios below 1 are flagged as invalid because the largest class count is at least as large as the smallest.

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

## 5. Duplicate Dataset Investigation

All 72 collected tasks were inspected for duplicate dataset IDs, dataset names and MD5 checksums.

| Check | Result |
|---|---:|
| Duplicate dataset IDs | 0 |
| Duplicate dataset names | 0 |
| Duplicate MD5 checksums | 0 |
| Available MD5 checksums | 72 |
| Missing MD5 checksums | 0 |

No exact duplicates were identified by these checks. However, different checksums do not establish dataset independence, as related datasets may contain different representations of the same observations.

## 6. Dataset Grouping

Stable dataset group IDs were assigned based on dataset provenance and potential relationships. Grouping decisions were made without using algorithm performance scores.

| Dataset group ID | Members | Number of tasks |
|---|---|---:|
| uci_multiple_features | mfeat-factors, mfeat-fourier, mfeat-karhunen, mfeat-morphological, mfeat-zernike, mfeat-pixel | 6 |
| nasa_mdp | pc1, pc3, pc4, kc1, kc2, jm1 | 6 |
| splice_junction_dna | splice, dna | 2 |
| wisconsin_breast_cancer | breast-w, wdbc | 2 |
| uci_pen_digits | optdigits, pendigits | 2 |

### 6.1. Grouping Decisions and Evidence

**Multiple Features**

The six datasets contain different feature representations of the same 2,000 handwritten digit observations. They must remain in the same evaluation group to prevent meta-level data leakage.

Source: https://archive.ics.uci.edu/dataset/72/multiple+features

**NASA Software Defect Datasets**

These datasets belong to the NASA software defect prediction collection distributed through software engineering repositories. They are grouped conservatively because of their related provenance. Identical observations across all six datasets have not been established.

Source: https://doi.org/10.1155/2016/7658207

**Splice and DNA**

The Statlog DNA dataset is a processed version of the original splice-junction dataset. Both are assigned to the same evaluation group.

Source: https://gitlab.com/data/d/openml/40670

**Wisconsin Breast Cancer**

The two datasets originate from related breast cancer research. They are grouped conservatively because potential patient overlap has not been ruled out.

Sources:

- https://www.openml.org/d/15
- https://www.openml.org/d/1510

**Optical and Pen-Based Recognition of Handwritten Digits**

The datasets use different representations and collection methods. Conservative grouping is applied because potential participant overlap has not been ruled out.

Sources:

- https://doi.org/10.24432/C50P49
- https://archive.ics.uci.edu/dataset/81/pen-based+recognition+of+handwritten+digits

**MNIST and Fashion-MNIST**

Although both datasets have identical dimensions, they represent different original observations. MNIST contains handwritten digits, whereas Fashion-MNIST contains clothing images. They remain in separate evaluation groups.

Source: https://research.zalando.com/project/fashion_mnist/fashion_mnist/

**Remaining datasets**

Datasets for which no shared source was identified during the audit were assigned individual group IDs using their OpenML dataset IDs.

Conservative grouping decisions are precautionary rather than proof of shared observations. Statistical independence between all remaining groups has not been established.

### 6.2. Grouping Results

- Total evaluation groups: 59
- Shared evaluation groups: 5
- Individual evaluation groups: 54
- Tasks belonging to shared groups: 18
- Missing dataset group IDs: 0

During meta-level evaluation, members of the same dataset group must not be distributed across training and testing partitions.

## 7. Task Usability and Final Audit Summary

Task usability was assessed using collection status, structural partition validity, feature counts, categorical declaration verification, training class coverage, partition sizes and group ID availability. The audit excludes tasks whose categorical declarations cannot be verified.

| Audit result | Count |
|---|---:|
| Total benchmark tasks | 72 |
| Successfully collected tasks | 72 |
| Collection failures | 0 |
| Valid partitions | 72 |
| Usable tasks | 72 |
| Excluded tasks | 0 |
| Evaluation groups | 59 |

All 72 tasks are eligible for benchmark evaluation according to the inventory-level audit.

Class imbalance and the identified categorical declaration discrepancy are retained as audit findings rather than automatic exclusion criteria.

The 59 evaluation groups are treated as independent units for meta-level splitting under the adopted grouping policy. This does not establish statistical independence or guarantee the absence of unidentified relationships.

Usability at this stage does not guarantee successful execution of all candidate algorithms. Runtime failures, memory limitations and additional input validation failures must be recorded according to the base-level benchmark protocol.

## 8. Reproducibility

The benchmark inventory can be regenerated from the existing collection outputs using:

`python -m src.benchmark.inventory`

The generated inventory is stored in:

`data/processed/benchmark_inventory.csv`

The inventory records collection status, failure reasons, class distribution flags, partition validity, feature type findings, dataset group IDs, grouping reasons, usability status and exclusion reasons.

## 9. Testing

Sixteen test cases were added to validate dataset grouping,
group ID stability, class distribution flags, partition
validity, feature type consistency and task usability.

All 75 tests passed successfully, including the 59 existing
tests and 16 new test cases.
