import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def split_columns(frame, categorical_columns):
    """Return numeric and categorical positions in their original order."""
    if categorical_columns is None:
        categorical_columns = []
    # the summary lists column names like "job". the actual job codes come from the rows.
    declared = set(categorical_columns)
    # catch a misspelled name before a job code gets treated like a measurement.
    for name in declared:
        if name not in frame.columns:
            raise ValueError(f"Unknown categorical columns: {name}")

    numeric = []
    categorical = []
    # a job code can be stored as an integer even though it names a category.
    for position, dtype in enumerate(frame.dtypes):
        name = frame.columns[position]
        if name not in declared and is_numeric_dtype(dtype) and not is_bool_dtype(dtype):
            numeric.append(position)
        else:
            categorical.append(position)
    return numeric, categorical


def finite_numbers(frame):
    # infinite readings count as missing for both the dataset summary and the models.
    return frame.astype(float).replace([np.inf, -np.inf], np.nan)
