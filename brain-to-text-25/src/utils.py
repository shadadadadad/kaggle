import os
import random
from dataclasses import dataclass
import yaml

import numpy as np


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_config(path: str) -> dict:
    """Loads a YAML config file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


@dataclass
class Config:
    cfg: dict

    def get(self, path: str, default=None):
        node = self.cfg
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

