"""Data scaling study: how does test log loss fall as training data grows?

Every run shares the same validation and test rows and the same vocabulary,
so the only thing that changes is N. With one time-ordered file, the held-out
rows are the most recent traffic and training uses the N rows just before them;
with separate benchmark files, training uses the first N rows of the train file. Then a power law is fit:

    log loss(N) = c + a * N^(-b)

c is the loss you'd approach with unlimited data at this model size; b says
how fast more data pays off. The fit predicts the loss at 2x and 10x the
largest run, which is the question a team asks before paying for more logs.

    python -m adfunnel.scaling --data data/train.txt --sizes 250000 500000 1000000 2000000 --model deepfm
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import curve_fit

from .data import Vocab, read_raw_keys
from .metrics import summarize
from .train import fit_model, parse_args as train_args, predict


def power_law(n, a, b, c):
    return c + a * np.power(n, -b)


def fit_power_law(sizes, losses) -> dict:
    """Fit log loss vs training rows, and refuse to report a plateau the data can't support.

    First tries the saturating law c + a*N^-b. If the fitted floor c is
    implausible (below half the best measured loss: click data is noisy, so the
    floor can't be near zero) or the fit is poor, the points haven't started to
    level off and c isn't identifiable. Then it reports the plain trend
    a*N^-b fit in log-log space and the loss drop per doubling of data, and
    labels any extrapolation "if the trend continues".
    """
    sizes = np.asarray(sizes, dtype=float)
    losses = np.asarray(losses, dtype=float)
    n_max = sizes.max()

    slope, intercept = np.polyfit(np.log(sizes), np.log(losses), 1)
    b2, a2 = -slope, float(np.exp(intercept))
    pred2 = a2 * sizes ** (-b2)
    r2_2 = 1 - float(np.sum((losses - pred2) ** 2)) / (float(np.sum((losses - losses.mean()) ** 2)) or 1e-12)
    trend = {"trend_a": a2, "trend_b": float(b2), "trend_r2": r2_2,
             "loss_drop_per_doubling_pct": float((1 - 2 ** (-b2)) * 100)}

    try:
        p0 = (losses[0] - losses[-1] + 1e-3, 0.3, losses[-1] * 0.98)
        (a, b, c), _ = curve_fit(power_law, sizes, losses, p0=p0, bounds=([0, 0, 0], [np.inf, 2.0, np.inf]), maxfev=20000)
        pred = power_law(sizes, a, b, c)
        r2 = 1 - float(np.sum((losses - pred) ** 2)) / (float(np.sum((losses - losses.mean()) ** 2)) or 1e-12)
    except RuntimeError:
        a = b = c = r2 = None

    if c is not None and c >= 0.5 * losses.min() and r2 >= 0.95:
        return {"kind": "saturating", "a": float(a), "b": float(b), "c": float(c), "r2": r2,
                "predicted_logloss_2x": float(power_law(2 * n_max, a, b, c)),
                "predicted_logloss_10x": float(power_law(10 * n_max, a, b, c)), **trend}
    return {"kind": "no plateau visible", "a": None, "b": None, "c": None, "r2": r2_2,
            "predicted_logloss_2x": float(a2 * (2 * n_max) ** (-b2)),
            "predicted_logloss_10x": float(a2 * (10 * n_max) ** (-b2)), **trend}


def refit(path: Path) -> dict:
    """Recompute the fit for an existing scaling.json (no retraining)."""
    result = json.loads(Path(path).read_text())
    pts = result["points"]
    result["power_law_fit"] = fit_power_law([p["train_rows"] for p in pts], [p["test"]["logloss"] for p in pts])
    Path(path).write_text(json.dumps(result, indent=2))
    describe(result["power_law_fit"])
    return result


def describe(fit: dict):
    if fit["kind"] == "saturating":
        print(f"fit: logloss = {fit['c']:.4f} + {fit['a']:.3f} * N^-{fit['b']:.3f}  (R^2 {fit['r2']:.3f}); "
              f"predicted at 10x data: {fit['predicted_logloss_10x']:.5f}")
    else:
        print(f"no plateau visible in this range: log loss falls {fit['loss_drop_per_doubling_pct']:.2f}% per doubling of data "
              f"(log-log fit R^2 {fit['trend_r2']:.3f}); if the trend continues, 10x data gives {fit['predicted_logloss_10x']:.5f}")


def run_study(data: str, sizes: list[int], model: str, test_rows: int, val_rows: int,
              min_count: int, out: Path, extra: list[str], val_data: str | None = None,
              test_data: str | None = None) -> dict:
    sizes = sorted(sizes)
    if val_data and test_data:
        # Separate files (random benchmark split): pool = first N training rows.
        y_tr, k_tr = read_raw_keys(data, max_rows=sizes[-1])
        y_va, k_va = read_raw_keys(val_data, max_rows=val_rows)
        y_te, k_te = read_raw_keys(test_data, max_rows=test_rows)
        if len(y_tr) < sizes[-1]:
            raise ValueError(f"need {sizes[-1]:,} training rows, file has {len(y_tr):,}")
        y = np.concatenate([y_tr, y_va, y_te])
        keys = np.concatenate([k_tr, k_va, k_te])
        val_rows, test_rows = len(y_va), len(y_te)
        split = "random (dataset's own files)"
    else:
        total = sizes[-1] + val_rows + test_rows
        y, keys = read_raw_keys(data, max_rows=total)
        if len(y) < total:
            raise ValueError(f"need {total:,} rows, file has {len(y):,}")
        split = "time-ordered (most recent rows held out)"
    pool = slice(0, sizes[-1])
    va = slice(sizes[-1], sizes[-1] + val_rows)
    te = slice(sizes[-1] + val_rows, sizes[-1] + val_rows + test_rows)
    vocab = Vocab.fit(keys[pool], min_count=min_count)  # fit on the training pool only
    ids = vocab.transform(keys)
    args = train_args(["--data", data, "--model", model, *extra])
    torch.set_num_threads(args.threads or os.cpu_count() or 1)

    points = []
    for n in sizes:
        tr = slice(sizes[-1] - n, sizes[-1])  # most recent n rows before validation
        print(f"== {model} on {n:,} rows")
        t = time.time()
        m, history, train_s = fit_model(ids[tr], y[tr], ids[va], y[va], vocab.size, args)
        test = summarize(y[te], predict(m, ids[te]))
        points.append({"train_rows": n, "test": test, "train_seconds": train_s, "epochs": len(history),
                       "wall_seconds": time.time() - t})
        print(f"   test logloss={test['logloss']:.5f} auc={test['auc']:.4f}")

    fit = fit_power_law([p["train_rows"] for p in points], [p["test"]["logloss"] for p in points]) if len(points) >= 3 else None
    result = {"model": model, "split": split, "val_rows": val_rows, "test_rows": test_rows, "vocab_size": vocab.size,
              "min_count": min_count, "points": points, "power_law_fit": fit}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scaling.json").write_text(json.dumps(result, indent=2))
    if fit:
        describe(fit)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="training file (not needed with --refit)")
    ap.add_argument("--refit", help="recompute the fit in an existing scaling.json, without retraining")
    ap.add_argument("--sizes", type=int, nargs="+", default=[250_000, 500_000, 1_000_000, 2_000_000])
    ap.add_argument("--model", default="deepfm")
    ap.add_argument("--test-rows", type=int, default=200_000)
    ap.add_argument("--val-rows", type=int, default=200_000)
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--out", default="runs/scaling")
    ap.add_argument("--val-data", default=None)
    ap.add_argument("--test-data", default=None)
    a, extra = ap.parse_known_args()
    if a.refit:
        refit(Path(a.refit))
        raise SystemExit(0)
    if not a.data:
        ap.error("--data is required unless you use --refit")
    run_study(a.data, a.sizes, a.model, a.test_rows, a.val_rows, a.min_count, Path(a.out), extra, a.val_data, a.test_data)
