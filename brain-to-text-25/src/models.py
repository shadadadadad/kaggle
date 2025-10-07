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


# --- CTC Model for Brain-to-Text ---
import torch
import torch.nn as nn

class CTCModel(nn.Module):
    """A simple RNN-based model for CTC loss."""

    def __init__(self, input_size, hidden_size, num_layers, vocab_size):
        super().__init__()
        self.rnn = nn.GRU(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input signals (batch, seq_len, features)

        Returns:
            torch.Tensor: Log probabilities for CTC loss (seq_len, batch, vocab_size)
        """
        self.rnn.flatten_parameters()
        x, _ = self.rnn(x)
        x = self.fc(x)
        # The CTCLoss from PyTorch expects log_probs, and input of shape (T, N, C)
        # T: sequence length, N: batch size, C: number of classes (including blank)
        return nn.functional.log_softmax(x, dim=2).permute(1, 0, 2)
