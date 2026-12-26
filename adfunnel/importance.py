"""Which features does the model rely on? Permutation importance per field.

Shuffling one field's column across the test rows breaks its link to the label
while keeping its distribution. The AUC drop is that field's importance. Used to
debug models (a field with zero importance may be broken upstream) and to
decide which features are worth their serving cost.

    python -m adfunnel.importance --run runs/dcnv2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import FEATURE_COLS
from .serve_bench import load_run
from .train import predict


def permutation_importance(run: Path, max_rows: int = 200_000, repeats: int = 2, seed: int = 0) -> dict:
    model, _ = load_run(run)
    base_model = model.m  # raw logits model
    x = np.load(run / "test_x.npy").astype(np.int64)
    y = np.load(run / "test_preds.npz")["y"]
    if len(x) > max_rows:
        x, y = x[:max_rows], y[:max_rows]
    rng = np.random.default_rng(seed)
    base_auc = float(roc_auc_score(y, predict(base_model, x)))
    drops = {}
    for j, name in enumerate(FEATURE_COLS):
        vals = []
        for _ in range(repeats):
            xp = x.copy()
            xp[:, j] = xp[rng.permutation(len(xp)), j]
            vals.append(base_auc - float(roc_auc_score(y, predict(base_model, xp))))
        drops[name] = float(np.mean(vals))
    ranked = sorted(drops.items(), key=lambda kv: -kv[1])
    result = {"base_auc": base_auc, "rows": int(len(y)), "repeats": repeats,
              "auc_drop": dict(ranked)}
    (run / "importance.json").write_text(json.dumps(result, indent=2))
    print(f"{run.name}: base AUC {base_auc:.4f}; top fields: " +
          ", ".join(f"{k} (-{v:.4f})" for k, v in ranked[:5]))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    permutation_importance(Path(a.run), a.max_rows, a.repeats)
