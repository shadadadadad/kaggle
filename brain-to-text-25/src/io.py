from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    return pd.read_csv(p)


def load_dataset(
    train_file: str,
    test_file: str,
    id_column: str,
    target_column: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train = read_table(train_file) if Path(train_file).exists() else pd.DataFrame()
    test = read_table(test_file) if Path(test_file).exists() else pd.DataFrame()

    y = pd.Series([], dtype=float)
    train_ids = pd.Series([], dtype=object)
    test_ids = pd.Series([], dtype=object)

    if not train.empty:
        if target_column and target_column in train:
            y = train[target_column]
        if id_column in train:
            train_ids = train[id_column]
    if not test.empty and id_column in test:
        test_ids = test[id_column]

    return train, test, y, test_ids if not test_ids.empty else test.get(id_column, pd.Series([], dtype=object))

