"""OpenML dataset collection, loading and saved holdout validation."""
from .collection import collect_datasets
from .loader import classification_task, configure_cache, load_dataset, load_saved_task
from .splits import partitions, split_dataset

__all__ = [
    "collect_datasets", "classification_task", "configure_cache", "load_dataset",
    "load_saved_task", "partitions", "split_dataset",
]
