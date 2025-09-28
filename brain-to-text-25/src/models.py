from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@dataclass
class ModelConfig:
    task: Literal["classification", "regression"]
    classification: str = "logistic"  # logistic|linear_svc
    regression: str = "ridge"         # ridge|lasso
    max_iter: int = 2000


def build_model(cfg: ModelConfig) -> Pipeline:
    if cfg.task == "classification":
        if cfg.classification == "linear_svc":
            base = LinearSVC()
        else:
            base = LogisticRegression(max_iter=cfg.max_iter, n_jobs=None)
    else:
        if cfg.regression == "lasso":
            base = Lasso(max_iter=cfg.max_iter)
        else:
            base = Ridge(max_iter=cfg.max_iter)

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("model", base),
    ])
    return pipe


def is_classification(task: str) -> bool:
    return task == "classification"

