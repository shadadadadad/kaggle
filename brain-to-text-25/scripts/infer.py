import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.io import load_dataset
from src.metrics import infer_task_type
from src.models import ModelConfig, build_model, is_classification
from src.utils import seed_everything, ensure_dir


def get_features(df: pd.DataFrame, id_col: str, target_col: str):
    cols = [c for c in df.columns if c not in {id_col, target_col}]
    X = df[cols].select_dtypes(include=[np.number]).fillna(0.0)
    return X, cols


def main(cfg_path: str):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg.get("seed", 42))

    train_file = cfg["data"]["train_file"]
    test_file = cfg["data"]["test_file"]
    id_col = cfg["data"]["id_column"]
    target_col = cfg["data"]["target_column"]

    train, test, y, test_ids = load_dataset(train_file, test_file, id_col, target_col)
    assert not test.empty, f"Test file not found or empty: {test_file}"

    task = infer_task_type(y, cfg.get("task", {}).get("type", None))

    # prepare features
    X_tr, _ = get_features(train, id_col, target_col) if not train.empty else (None, [])
    X_te, _ = get_features(test, id_col, target_col)

    # Train a single model on all training data and predict test
    if not train.empty:
        y_arr = y.values
        if task == "classification" and not np.issubdtype(y_arr.dtype, np.integer):
            y_arr = pd.Series(y_arr).astype("category").cat.codes.values
        model_cfg = ModelConfig(
            task=task,
            classification=cfg["model"].get("classification", "logistic"),
            regression=cfg["model"].get("regression", "ridge"),
            max_iter=cfg["training"].get("max_iter", 2000),
        )
        model = build_model(model_cfg)
        model.fit(X_tr, y_arr)
        te_pred = model.predict(X_te)
    else:
        # Attempt to load fold models and average predictions
        preds = []
        idx = 0
        while True:
            path = Path(cfg["artifacts"]["dir"]) / f"model_fold{idx}.joblib"
            if not path.exists():
                break
            import joblib

            m = joblib.load(path)
            preds.append(m.predict(X_te))
            idx += 1
        if not preds:
            raise RuntimeError("No training data and no saved fold models found.")
        te_pred = np.mean(preds, axis=0)

    # Save submission
    ensure_dir(Path(cfg["submission"]["output_path"]).parent.as_posix())
    sub = pd.DataFrame({
        id_col: test_ids,
        cfg["submission"]["prediction_column"]: te_pred,
    })
    sub.to_csv(cfg["submission"]["output_path"], index=False)
    print(f"Saved submission to {cfg['submission']['output_path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    args = parser.parse_args()
    main(args.config)

