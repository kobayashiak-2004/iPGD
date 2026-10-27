import numpy as np
import pandas as pd
import torch
from ipgd.data import extract_dataset_split
from ipgd.models import load_saved_artifacts
from ipgd.paths import DEFAULT_OUTPUT_DIR
from ipgd.preprocessing import build_feature_layout, preprocess_rows
from ipgd.ipgd_attack.gradient import binary_from_probabilities, predict_probabilities
from ipgd.cafa_attack.tabpgd import random_init_under_structure_constraint
DATASETS = ('adult','bank','german')


def build_structure_constraints(training_rows, preprocessor, checkpoint, random_state=0):
    """Fit independent marginals on TRAIN data and generate raw synthetic rows.

    Numeric moments use the fitted training imputer/scaler. Category frequencies
    use the same imputer, so missing values follow the existing preprocessing.
    No original row is selected, and no preprocessor is refitted.
    """
    numeric, groups = build_feature_layout(preprocessor, checkpoint)
    numeric_columns = list(checkpoint.get("numerical_columns", []))
    categorical_columns = list(checkpoint.get("categorical_columns", []))
    if training_rows.empty:
        raise ValueError("Training rows are required to estimate category frequencies.")
    rng = np.random.default_rng(random_state)
    means = scales = np.array([])
    if numeric_columns:
        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        means = scaler.mean_
        scales = np.sqrt(scaler.var_)
    categories = []
    probabilities = []
    if categorical_columns:
        transformer = preprocessor.named_transformers_["cat"]
        imputed = transformer.named_steps["imputer"].transform(training_rows[categorical_columns])
        categories = transformer.named_steps["onehot"].categories_
        for offset, values in enumerate(categories):
            counts = np.array([(imputed[:, offset] == value).sum() for value in values], dtype=float)
            if counts.sum() == 0:
                raise ValueError("Training categories do not match the fitted encoder.")
            probabilities.append(counts / counts.sum())

    def sample():
        raw = dict(zip(numeric_columns, rng.normal(means, scales)))
        for column, values, weights in zip(categorical_columns, categories, probabilities):
            raw[column] = rng.choice(values, p=weights)
        return preprocess_rows(preprocessor, pd.DataFrame([raw]), torch.device("cpu"))[0]

    return {
        "sample": sample,
        "numeric_features": numeric,
        "onehot_groups": [list(range(group.start, group.stop)) for group in groups],
    }
