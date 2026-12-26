"""Train and evaluate a CTR model.

Example:
    python -m adfunnel.train --data data/train.txt --max-rows 2000000 --model deepfm

Writes runs/<name>/: model.pt, vocab.npz, config.json, metrics.json, test_preds.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import N_FIELDS, build_splits, build_splits_from_files, negative_downsample
from .metrics import correct_downsampling, summarize
from .models import build_model


def predict(model: nn.Module, x: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[i:i + batch_size])
            out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out).astype(np.float64)


def fit_model(x_tr, y_tr, x_val, y_val, vocab_size: int, args):
    """Train with early stopping on validation log loss. Returns (best model, history, train seconds)."""
    torch.manual_seed(args.seed)
    model = build_model(args.model, vocab_size, N_FIELDS, embed_dim=args.embed_dim,
                        hidden=tuple(args.hidden), dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))
    best, best_state, history, bad, train_s = float("inf"), None, [], 0, 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t = time.time()
        perm = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        train_s += time.time() - t
        vm = summarize(y_val, correct_downsampling(predict(model, x_val), args.neg_keep))
        history.append({"epoch": epoch, "train_loss": total / len(yt), "val": vm, "epoch_seconds": time.time() - t})
        print(f"  epoch {epoch}: train_loss={total / len(yt):.5f} val_auc={vm['auc']:.4f} val_logloss={vm['logloss']:.5f}")
        if vm["logloss"] < best - 1e-5:
            best, bad = vm["logloss"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("  early stop: validation log loss stopped improving")
                break
    model.load_state_dict(best_state)
    return model, history, train_s


def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads or os.cpu_count() or 1)
    out = Path(args.out) / (args.name or f"{args.model}")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.val_data or args.test_data:
        if not (args.val_data and args.test_data):
            raise SystemExit("give both --val-data and --test-data, or neither")
        s = build_splits_from_files(args.data, args.val_data, args.test_data, max_rows=args.max_rows,
                                    val_rows=args.val_rows, test_rows=args.test_rows, min_count=args.min_count)
        split = "random (dataset's own train/validation/test files)"
    else:
        s = build_splits(args.data, max_rows=args.max_rows, min_count=args.min_count)
        split = "time-ordered (file order, 80/10/10)"
    load_s = time.time() - t0
    x_tr, y_tr = negative_downsample(s.x_train, s.y_train, args.neg_keep, seed=args.seed)
    print(f"rows train={len(s.y_train):,} (after neg sampling {len(y_tr):,}) val={len(s.y_val):,} "
          f"test={len(s.y_test):,} vocab={s.vocab.size:,} load={load_s:.1f}s")

    model, history, train_s = fit_model(x_tr, y_tr, s.x_val, s.y_val, s.vocab.size, args)
    p_test = correct_downsampling(predict(model, s.x_test), args.neg_keep)
    test = summarize(s.y_test, p_test)
    print(f"TEST auc={test['auc']:.4f} logloss={test['logloss']:.5f} NE={test['normalized_entropy']:.4f} "
          f"calibration={test['calibration_ratio']:.3f}")

    n_params = sum(p.numel() for p in model.parameters())
    torch.save(model.state_dict(), out / "model.pt")
    s.vocab.save(out / "vocab.npz")
    config = {k: v for k, v in vars(args).items()}
    config.update(vocab_size=s.vocab.size, n_fields=N_FIELDS, n_params=n_params)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    metrics = {"test": test, "split": split, "history": history, "rows": {"train": len(s.y_train), "train_used": len(y_tr),
               "val": len(s.y_val), "test": len(s.y_test)}, "load_seconds": load_s, "train_seconds": train_s,
               "n_params": n_params, "torch": torch.__version__, "threads": torch.get_num_threads()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # Test predictions in row order, for the pacing simulator.
    np.savez_compressed(out / "test_preds.npz", p=p_test, y=s.y_test)
    np.savez_compressed(out / "val_preds.npz", p=correct_downsampling(predict(model, s.x_val), args.neg_keep), y=s.y_val)
    np.save(out / "test_x.npy", s.x_test.astype(np.int32))  # for feature importance and int8 accuracy checks
    return metrics


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Criteo train.txt (TSV) or CSV with a Label header")
    ap.add_argument("--max-rows", type=int, default=None, help="read only the first N training rows")
    ap.add_argument("--val-data", default=None, help="separate validation file (use with --test-data)")
    ap.add_argument("--test-data", default=None, help="separate test file (use with --val-data)")
    ap.add_argument("--val-rows", type=int, default=None, help="read only the first N validation rows")
    ap.add_argument("--test-rows", type=int, default=None, help="read only the first N test rows")
    ap.add_argument("--model", default="deepfm", choices=["lr", "fm", "deepfm", "dcnv2"])
    ap.add_argument("--name", default=None, help="run folder name (default: model name)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--neg-keep", type=float, default=1.0, help="fraction of negatives kept in training")
    ap.add_argument("--embed-dim", type=int, default=16)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
