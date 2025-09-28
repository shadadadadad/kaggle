import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report

from src.io import load_dataset
from src.metrics import infer_task_type, get_metric
from src.models import ModelConfig, build_model, is_classification
from src.cv import make_folds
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

    train, test, y, _ = load_dataset(train_file, test_file, id_col, target_col)
    assert not train.empty, f"Training file not found or empty: {train_file}"

    task = infer_task_type(y, cfg.get("task", {}).get("type", None))

    X, feat_cols = get_features(train, id_col, target_col)
    y_arr = y.values

    if task == "classification" and not np.issubdtype(y_arr.dtype, np.integer):
        # try to convert to categorical codes
        y_arr = pd.Series(y_arr).astype("category").cat.codes.values

    # CV setup
    n_splits = cfg["cv"]["n_splits"]
    shuffle = cfg["cv"]["shuffle"]
    stratify_cfg = cfg["cv"].get("stratify", "auto")
    stratify = (stratify_cfg == True) or (stratify_cfg == "auto" and task == "classification")
    kf = make_folds(n_splits, shuffle, stratify, y_arr)

    # Model config
    model_cfg = ModelConfig(
        task=task,
        classification=cfg["model"].get("classification", "logistic"),
        regression=cfg["model"].get("regression", "ridge"),
        max_iter=cfg["training"].get("max_iter", 2000),
    )

    # Artifacts
    art_dir = Path(cfg["artifacts"]["dir"]) 
    ensure_dir(str(art_dir))
    oof = np.zeros(len(X))
    preds = []

    metric_fn = get_metric(task)

    for fold, (trn_idx, val_idx) in enumerate(kf.split(X, y_arr if stratify else None)):
        X_tr, X_va = X.iloc[trn_idx], X.iloc[val_idx]
        y_tr, y_va = y_arr[trn_idx], y_arr[val_idx]

        model = build_model(model_cfg)
        model.fit(X_tr, y_tr)

        va_pred = model.predict(X_va)
        oof[val_idx] = va_pred

        # save fold model
        try:
            import joblib

            joblib.dump(model, art_dir / f"model_fold{fold}.joblib")
        except Exception:
            pass

        score = metric_fn(y_va, va_pred)
        print(f"Fold {fold} {task} score: {score:.6f}")

        if is_classification(task):
            try:
                print(classification_report(y_va, va_pred))
            except Exception:
                pass

    # overall CV
    cv_score = metric_fn(y_arr, oof)
    print(f"CV {task} score: {cv_score:.6f}")

    # Save OOF
    oof_df = train[[id_col, target_col]].copy()
    oof_df["oof_pred"] = oof
    oof_df.to_csv(cfg["artifacts"]["oof_file"], index=False)
    print(f"Saved OOF to {cfg['artifacts']['oof_file']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    args = parser.parse_args()
    main(args.config)

