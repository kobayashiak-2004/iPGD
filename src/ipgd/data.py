import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from ipgd.paths import OPENML_DATA_HOME
OPENML_DATASETS = {'adult':1590, 'bank':1461, 'german':31}


def load_openml_dataset(dataset_name):
    data_id = OPENML_DATASETS[dataset_name]

    X, y = fetch_openml(
        data_id=data_id,
        as_frame=True,
        return_X_y=True,
        data_home=str(OPENML_DATA_HOME),
    )

    # yがDataFrameで返る場合があるためSeriesに統一
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    # 欠損ラベルがある場合は除外
    valid_index = y.notna()
    X = X.loc[valid_index].copy()
    y = y.loc[valid_index].copy()

    return X, y


def extract_rows_from_training_split(
    dataset_name,
    label_encoder,
    sample_size,
    random_state,
):
    X, y = load_openml_dataset(dataset_name)
    y_encoded = label_encoder.transform(y.astype(str)).astype(int)
    y_encoded = pd.Series(y_encoded, index=X.index, name="target")

    X_train, _, y_train, _ = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    sample_size = min(sample_size, len(X_train))
    sampled_X = X_train.sample(n=sample_size, random_state=random_state)
    sampled_y = y_train.loc[sampled_X.index].astype(int)

    return sampled_X, sampled_y


def extract_dataset_split(dataset_name, label_encoder, split="test"):
    """Recreate the train/test split used during training.

    The returned frames retain the original OpenML row index so callers can
    pair results from multiple attack methods without relying on row order.
    """
    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'.")

    X, y = load_openml_dataset(dataset_name)
    y_encoded = label_encoder.transform(y.astype(str)).astype(int)
    y_encoded = pd.Series(y_encoded, index=X.index, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )
    if split == "train":
        return X_train, y_train.astype(int)
    return X_test, y_test.astype(int)
