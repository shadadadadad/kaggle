import argparse
import pandas as pd
from src.metrics import word_error_rate


def main(truth_csv: str, pred_csv: str, text_col: str = "text"):
    tdf = pd.read_csv(truth_csv)
    pdf = pd.read_csv(pred_csv)
    assert text_col in tdf and text_col in pdf, f"Missing column '{text_col}'"
    n = min(len(tdf), len(pdf))
    wer = word_error_rate(tdf[text_col].iloc[:n].tolist(), pdf[text_col].iloc[:n].tolist())
    print(f"WER: {wer:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("truth_csv", type=str)
    ap.add_argument("pred_csv", type=str)
    ap.add_argument("--text_col", type=str, default="text")
    args = ap.parse_args()
    main(args.truth_csv, args.pred_csv, args.text_col)

