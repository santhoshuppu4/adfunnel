"""Fix calibration after training and show the before/after.

Fits isotonic regression (a monotone mapping, so ranking and AUC barely move)
on the validation split, then applies it to the test split. Writes
calibration.json with metrics and reliability-diagram bins for both.

    python -m adfunnel.calibrate --run runs/dcnv2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .metrics import summarize


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> list[dict]:
    order = np.argsort(p)
    return [{"mean_pred": float(p[b].mean()), "actual_ctr": float(y[b].mean()), "n": int(len(b))}
            for b in np.array_split(order, n_bins) if len(b)]


def calibrate(run: Path) -> dict:
    val = np.load(run / "val_preds.npz")
    test = np.load(run / "test_preds.npz")
    iso = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit(val["p"], val["y"])
    p_cal = iso.predict(test["p"])
    result = {
        "method": "isotonic regression fit on the validation split",
        "before": summarize(test["y"], test["p"]),
        "after": summarize(test["y"], p_cal),
        "bins_before": reliability_bins(test["y"], test["p"]),
        "bins_after": reliability_bins(test["y"], p_cal),
    }
    (run / "calibration.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(run / "test_preds_calibrated.npz", p=p_cal, y=test["y"])
    b, a = result["before"], result["after"]
    print(f"{run.name}: ECE {b['ece']:.4f} -> {a['ece']:.4f} | calibration {b['calibration_ratio']:.3f} -> "
          f"{a['calibration_ratio']:.3f} | log loss {b['logloss']:.5f} -> {a['logloss']:.5f} | AUC {b['auc']:.4f} -> {a['auc']:.4f}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    for r in ap.parse_args().run:
        calibrate(Path(r))
