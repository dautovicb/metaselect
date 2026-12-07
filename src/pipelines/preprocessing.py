import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ..columns import finite_numbers, split_columns


def category_token(value):
    if pd.isna(value):
        return "M"
    # a missing job can make pandas store code 1 as 1.0. both mean the same job.
    if isinstance(value, (float, np.floating)) and value.is_integer():
        value = int(value)
    return "V" + str(value)


def category_tokens(frame):
    # plain objects let us handle missing cells in pandas categorical columns too.
    return frame.astype(object).map(category_token)


def preprocessing(frame, categorical_columns, scale):
    numeric, categorical = split_columns(frame, categorical_columns)

    # keep even an entirely missing training column: its fill value is zero.
    number_steps = [
        ("finite", FunctionTransformer(finite_numbers)),
        # training ages 20, 30, 40 give a middle value of 30. a missing test age
        # then gets 30 in the model input. the original test row keeps its blank.
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    # fill the gaps first so the average and spread use the same values the model sees.
    if scale:
        # measure distance from the training mean in units of the training spread.
        # a constant column uses a divisor of one so scaling cannot divide by zero.
        number_steps.append(("scale", StandardScaler()))
    # splitting rows can put the only customer with a rare job in the test set.
    # a missing job also gets its own indicator only if training contained a missing job.
    categories = make_pipeline(
        FunctionTransformer(category_tokens),
        # if training jobs are 1 and 2, job 2 becomes [0, 1]. a new job 99 becomes
        # [0, 0] because neither job matches. the other inputs still count.
        OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
    )
    # keep the same layout for all models: numbers first, then yes/no columns.
    # dense storage keeps every zero explicit. xgboost can read omitted entries as missing.
    return ColumnTransformer([
        ("numeric", Pipeline(number_steps), numeric),
        ("categorical", categories, categorical),
    ])
