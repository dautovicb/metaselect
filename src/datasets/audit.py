import json
import math

def audit_class_distribution(inventory, meta_features):
    """Inspect and flag training class distributions."""

    class_columns = [
        "task_id",
        "split_id",
        "n_classes",
        "majority_class_ratio",
        "minority_class_ratio",
        "imbalance_ratio",
        "class_entropy"
    ]

    inventory = inventory.merge(
        meta_features[class_columns],
        on=["task_id", "split_id"],
        how="left",
        validate="one_to_one"
    )

    inventory["class_imbalance_flag"] = "not_available"

    ratio = inventory["imbalance_ratio"]

    inventory.loc[
        ratio < 1,
        "class_imbalance_flag"
    ] = "invalid"

    inventory.loc[
        (ratio >= 1) & (ratio < 3),
        "class_imbalance_flag"
    ] = "low"

    inventory.loc[
        (ratio >= 3) & (ratio < 10),
        "class_imbalance_flag"
    ] = "moderate"

    inventory.loc[
        ratio >= 10,
        "class_imbalance_flag"
    ] = "high"

    return inventory

def validate_partitions(inventory, data_dir):
    """Validate saved training and testing partitions."""

    inventory["partition_status"] = "not_available"
    inventory["partition_issues"] = ""

    for index, row in inventory.iterrows():

        if row["collection_status"] != "collected":
            continue

        issues = []

        try:
            split_path = data_dir / row["split_file"]

            with open(split_path, encoding="utf-8") as file:
                split = json.load(file)

            train = split["train_positions"]
            test = split["test_positions"]

            total_samples = int(row["total_n_samples"])

            train_set = set(train)
            test_set = set(test)

            if any(type(i) is not int for i in train + test):
                issues.append("Non-integer row positions")

            if train_set.intersection(test_set):
                issues.append("Train/test overlap")

            if len(train) != len(train_set):
                issues.append("Duplicate training indices")

            if len(test) != len(test_set):
                issues.append("Duplicate testing indices")

            if train_set.union(test_set) != set(range(total_samples)):
                issues.append("Incomplete or invalid row coverage")

            if len(train) != int(row["train_rows"]):
                issues.append("Training size mismatch")

            if len(test) != int(row["test_rows"]):
                issues.append("Testing size mismatch")

            expected_test_rows = (total_samples + 4) // 5

            if len(test) != expected_test_rows:
                issues.append("Unexpected test partition size")

            if split["task_id"] != row["task_id"]:
                issues.append("Task ID mismatch")

            if split["dataset_id"] != row["dataset_id"]:
                issues.append("Dataset ID mismatch")

            if split["split_id"] != row["split_id"]:
                issues.append("Split ID mismatch")

        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(str(error))

        if issues:
            inventory.at[index, "partition_status"] = "invalid"
        else:
            inventory.at[index, "partition_status"] = "valid"

        inventory.at[index, "partition_issues"] = "; ".join(issues)

    return inventory

def audit_feature_types(inventory, meta_features):
    """Inspect feature types and categorical declarations."""

    feature_columns = [
        "task_id",
        "split_id",
        "n_features",
        "numeric_ratio"
    ]

    inventory = inventory.merge(
        meta_features[feature_columns],
        on=["task_id", "split_id"],
        how="left",
        validate="one_to_one"
    )

    inventory["n_categorical_features"] = None
    inventory["feature_type"] = "not_available"
    inventory["feature_type_flag"] = "not_available"
    inventory["categorical_declaration_status"] = "not_available"
    inventory["feature_type_issues"] = ""

    for index, row in inventory.iterrows():

        if row["collection_status"] != "collected":
            continue

        issues = []
        declaration_issues = []

        try:
            total_features = int(row["total_n_features"])
            numeric_ratio = float(row["numeric_ratio"])

            categorical = json.loads(row["categorical_columns"])

            if not isinstance(categorical, list):
                raise ValueError("Invalid categorical declaration")

            if not all(isinstance(col, str) for col in categorical):
                raise ValueError("Invalid categorical column names")

            n_categorical = len(categorical)

            inventory.at[index, "n_categorical_features"] = n_categorical

            if total_features <= 0:
                raise ValueError("Invalid number of features")

            if n_categorical > total_features:
                declaration_issues.append(
                    "Too many categorical columns"
                )

            if len(set(categorical)) != n_categorical:
                declaration_issues.append(
                    "Duplicate categorical column names"
                )

            if int(row["n_features"]) != total_features:
                issues.append("Feature count mismatch")

            if not 0 <= numeric_ratio <= 1:
                issues.append("Invalid numeric ratio")

            else:
                if numeric_ratio == 1:
                    feature_type = "numeric"

                elif numeric_ratio == 0:
                    feature_type = "non_numeric"

                else:
                    feature_type = "mixed"

                inventory.at[index, "feature_type"] = feature_type

                expected_ratio = (
                    total_features - n_categorical
                ) / total_features

                if not math.isclose(
                    numeric_ratio,
                    expected_ratio,
                    abs_tol=1e-8
                ):
                    declaration_issues.append(
                        "Numeric ratio differs from categorical declaration"
                    )

            if declaration_issues:
                inventory.at[
                    index, "categorical_declaration_status"
                ] = "flagged"

            else:
                inventory.at[
                    index, "categorical_declaration_status"
                ] = "consistent"

        except (ValueError, TypeError, KeyError, OverflowError) as error:
            issues.append(str(error))

            inventory.at[
                index, "categorical_declaration_status"
            ] = "not_verified"

        issues.extend(declaration_issues)

        if issues:
            inventory.at[index, "feature_type_flag"] = "flagged"
        else:
            inventory.at[index, "feature_type_flag"] = "ok"

        inventory.at[index, "feature_type_issues"] = "; ".join(issues)

    return inventory

def assess_task_usability(inventory):
    """Determine whether tasks are eligible for benchmark evaluation."""

    inventory = inventory.copy()

    inventory["usability_status"] = "not_available"
    inventory["exclusion_reason"] = ""

    for index, row in inventory.iterrows():

        reasons = []

        if row["collection_status"] != "collected":
            reasons.append("Dataset not successfully collected")

            if row["failure_reason"]:
                reasons.append(str(row["failure_reason"]))

        else:

            if row["partition_status"] != "valid":
                reasons.append("Invalid or unavailable partition")

            if row["total_n_features"] < 1:
                reasons.append("No input features")

            if row.get("categorical_declaration_status") == "not_verified":
                reasons.append("Categorical declarations could not be verified")

            if row["n_classes"] < 2:
                reasons.append("Fewer than two training classes")

            if row["n_classes"] != row["total_n_classes"]:
                reasons.append("Training partition does not contain all classes")

            if row["train_rows"] < 1 or row["test_rows"] < 1:
                reasons.append("Empty training or testing partition")

            if not row["dataset_group_id"]:
                reasons.append("Missing dataset group ID")

        if reasons:
            inventory.at[index, "usability_status"] = "excluded"
        else:
            inventory.at[index, "usability_status"] = "usable"

        inventory.at[index, "exclusion_reason"] = "; ".join(reasons)

    return inventory
