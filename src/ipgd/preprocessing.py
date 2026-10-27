from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def make_onehot_encoder():
    """
    scikit-learnのバージョン差を吸収するための関数。
    新しめのバージョンでは sparse_output=False、
    古いバージョンでは sparse=False を使う。
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_columns(X):
    """
    object, category, bool型をカテゴリ属性として扱う。
    それ以外の数値型を数値属性として扱う。
    """
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    return categorical_columns, numerical_columns


def encode_target(y):
    """
    BCEWithLogitsLoss用に目的変数を0/1へ変換する。
    """
    le = LabelEncoder()
    y_encoded = le.fit_transform(y.astype(str))

    if len(le.classes_) != 2:
        raise ValueError(f"二値分類ではありません。classes={le.classes_}")

    return y_encoded.astype(np.float32), le


def build_preprocessor(categorical_columns, numerical_columns):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot_encoder())
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_columns),
            ("cat", categorical_transformer, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


def to_numpy(value):
    if hasattr(value, "toarray"):
        return value.toarray()
    return np.asarray(value)


def preprocess_rows(preprocessor, rows, device):
    processed_rows = preprocessor.transform(rows)
    processed_rows = to_numpy(processed_rows)
    return torch.tensor(processed_rows, dtype=torch.float32, device=device)


@dataclass(frozen=True)
class OneHotGroup:
    name: str
    start: int
    stop: int
    categories: tuple


def get_onehot_encoder(preprocessor):
    cat_transformer = preprocessor.named_transformers_.get("cat")
    if cat_transformer is None or cat_transformer == "drop":
        return None
    return cat_transformer.named_steps.get("onehot")


def build_feature_layout(preprocessor, checkpoint):
    numerical_columns = list(checkpoint.get("numerical_columns", []))
    categorical_columns = list(checkpoint.get("categorical_columns", []))
    input_dim = int(checkpoint["input_dim"])

    numerical_indices = list(range(len(numerical_columns)))
    onehot_groups = []
    cursor = len(numerical_columns)

    onehot_encoder = get_onehot_encoder(preprocessor)
    categories_by_column = [] if onehot_encoder is None else onehot_encoder.categories_

    if len(categories_by_column) != len(categorical_columns):
        raise ValueError(
            "Saved model metadata and fitted one-hot encoder disagree about "
            "categorical columns."
        )

    for column_name, categories in zip(categorical_columns, categories_by_column):
        category_tuple = tuple(str(category) for category in categories)
        start = cursor
        stop = cursor + len(category_tuple)
        onehot_groups.append(
            OneHotGroup(
                name=column_name,
                start=start,
                stop=stop,
                categories=category_tuple,
            )
        )
        cursor = stop

    if cursor != input_dim:
        raise ValueError(
            f"Feature layout has {cursor} columns, but the model expects {input_dim}."
        )

    return numerical_indices, onehot_groups
