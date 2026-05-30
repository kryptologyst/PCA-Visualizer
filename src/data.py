import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from loguru import logger
from typing import Tuple

DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer, "digits": load_digits}

def load_data(dataset_name="wine"):
    loader = DATASETS.get(dataset_name, load_wine)
    data = loader()
    X, y = data.data, data.target
    fn = list(data.feature_names) if hasattr(data, "feature_names") else [f"f{i}" for i in range(X.shape[1])]
    logger.info(f"{dataset_name}: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y, fn
