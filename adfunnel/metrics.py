"""Ranking and calibration metrics used for ads models.

Why calibration matters here: an ad's rank and price come from
eCPM = bid x pCTR. A model with great AUC that predicts 2x the true click rate
makes the system overbid, so we report calibration next to AUC.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

EPS = 1e-7


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def normalized_entropy(y: np.ndarray, p: np.ndarray) -> float:
    """Log loss divided by the log loss of always predicting the base rate (lower is better, <1 beats the base rate)."""
    base = float(np.clip(np.mean(y), EPS, 1 - EPS))
    h = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return logloss(y, p) / h


def calibration_ratio(y: np.ndarray, p: np.ndarray) -> float:
    """Mean predicted CTR over observed CTR. 1.0 is perfectly calibrated on average."""
    return float(np.mean(p) / max(np.mean(y), EPS))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 20) -> float:
    """ECE over equal-count bins of predictions (robust when most pCTRs are small)."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    n = len(p)
    return float(sum(len(b) / n * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def correct_downsampling(p: np.ndarray, keep_rate: float) -> np.ndarray:
    """Undo negative downsampling: q = p / (p + (1 - p) / w).

    Training on a sample that keeps only a fraction w of negatives inflates
    predicted CTR; this maps predictions back to the original traffic.
    """
    p = np.asarray(p, dtype=np.float64)
    return p / (p + (1 - p) / keep_rate)


def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": float(roc_auc_score(y, p)),
        "logloss": logloss(y, p),
        "normalized_entropy": normalized_entropy(y, p),
        "calibration_ratio": calibration_ratio(y, p),
        "ece": expected_calibration_error(y, p),
        "ctr": float(np.mean(y)),
        "n": int(len(y)),
    }
