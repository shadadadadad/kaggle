from typing import Iterable, List, Literal, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error

# ----------------------
# Sequence metrics (WER)
# ----------------------
_PUNCT_TO_DROP = set(",.;:!?()[]{}\"“”’‘—–-”)  # apostrophes kept out intentionally


def _normalize_for_wer(text: str) -> List[str]:
    if text is None:
        return []
    s = text.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT_TO_DROP)
    # collapse whitespace
    s = " ".join(s.split())
    # split into words (keep apostrophes inside words)
    return s.split(" ") if s else []


def _edit_distance(a: List[str], b: List[str]) -> int:
    # classic DP Levenshtein at word level
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, :] = np.arange(m + 1)
    dp[:, 0] = np.arange(n + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,      # deletion
                dp[i, j - 1] + 1,      # insertion
                dp[i - 1, j - 1] + cost,  # substitution
            )
    return int(dp[n, m])


def word_error_rate(truths: Iterable[str], preds: Iterable[str]) -> float:
    total_edits = 0
    total_words = 0
    for t, p in zip(truths, preds):
        tw = _normalize_for_wer(t)
        pw = _normalize_for_wer(p)
        total_edits += _edit_distance(tw, pw)
        total_words += len(tw)
    return float(total_edits) / max(1, total_words)


def infer_task_type(y, task_type: Optional[str] = None) -> Literal["classification", "regression"]:
    if task_type in {"classification", "regression"}:
        return task_type
    # auto: if y has few unique values and is integer-like => classification
    if y is None or len(y) == 0:
        return "regression"  # default fallback
    unique = np.unique(y)
    if len(unique) <= 20 and np.allclose(unique, unique.astype(int)):
        return "classification"
    return "regression"


def get_metric(task: str, name: Optional[str] = None):
    # Keep tabular defaults
    if task == "classification":
        return lambda y_true, y_pred: accuracy_score(y_true, y_pred)
    if task == "regression":
        return lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred))
    # For sequence-to-text, allow explicit WER
    if name == "wer":
        return word_error_rate
    # Fallback
    return lambda y_true, y_pred: np.nan
