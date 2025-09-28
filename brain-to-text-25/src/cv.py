from typing import Optional

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold


def make_folds(n_splits: int, shuffle: bool, stratify: Optional[bool], y=None, random_state: int = 42):
    if stratify is True and y is not None and len(np.unique(y)) > 1:
        return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

