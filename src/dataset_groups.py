DATASET_GROUPS = {
    "uci_multiple_features": {
        12, 14, 16, 18, 22, 40979
    },
    "splice_junction_dna": {
        46, 40670
    },
    "nasa_mdp": {
        1049, 1050, 1053, 1063, 1067, 1068
    },
    "wisconsin_breast_cancer": {
        15, 1510
    },
    "uci_pen_digits": {
        28, 32
    }
}


def assign_dataset_groups(inventory):
    """Assign stable dataset groups based on dataset provenance."""

    inventory = inventory.copy()

    inventory["dataset_group_id"] = None
    inventory["grouping_reason"] = ""

    group_mapping = {}

    for group_id, dataset_ids in DATASET_GROUPS.items():
        for dataset_id in dataset_ids:

            if dataset_id in group_mapping:
                raise ValueError(
                    f"Dataset {dataset_id} belongs to multiple groups"
                )

            group_mapping[dataset_id] = group_id

    for index, row in inventory.iterrows():

        if row["collection_status"] != "collected":
            continue

        dataset_id = int(row["dataset_id"])

        if dataset_id in group_mapping:

            group_id = group_mapping[dataset_id]
            reason = "Known or potentially related dataset family"

        else:

            group_id = f"openml_{dataset_id}"
            reason = "No shared source identified during audit"

        inventory.at[index, "dataset_group_id"] = group_id
        inventory.at[index, "grouping_reason"] = reason

    return inventory