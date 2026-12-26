"""Export a trained model to ONNX and measure ranking latency.

A ranking request scores many candidate ads for one user, so we time whole
batches (1, 100 and 1,000 candidates) and report p50/p95/p99 per request.

Also builds an INT8 version (dynamic quantization: weights and embedding tables
stored as 8-bit integers) and reports what it costs in accuracy (test AUC on
real rows) for what it saves in size and latency.

Example:
    python -m adfunnel.serve_bench --run runs/deepfm
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import roc_auc_score

from .models import build_model


class WithSigmoid(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x))


def load_run(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    model = build_model(cfg["model"], cfg["vocab_size"], cfg["n_fields"], embed_dim=cfg["embed_dim"],
                        hidden=tuple(cfg["hidden"]), dropout=cfg["dropout"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    return WithSigmoid(model).eval(), cfg


def export_onnx(model, cfg, path: Path):
    dummy = torch.zeros((4, cfg["n_fields"]), dtype=torch.int64)
    torch.onnx.export(model, (dummy,), str(path), input_names=["x"], output_names=["pctr"],
                      dynamic_axes={"x": {0: "batch"}, "pctr": {0: "batch"}}, opset_version=17, dynamo=False)


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def bench(fn, x, iters: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t) * 1000)
    r = percentiles(times)
    r["candidates_per_sec"] = float(len(x) / (r["mean_ms"] / 1000))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000])
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1, help="intra-op threads for both runtimes")
    ap.add_argument("--no-int8", action="store_true", help="skip the INT8 quantized model")
    ap.add_argument("--accuracy-rows", type=int, default=200_000, help="test rows used to compare FP32 vs INT8 AUC")
    args = ap.parse_args(argv)

    run = Path(args.run)
    model, cfg = load_run(run)
    onnx_path = run / "model.onnx"
    export_onnx(model, cfg, onnx_path)

    torch.set_num_threads(args.threads)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    sess8 = None
    if not args.no_int8:
        int8_path = run / "model.int8.onnx"
        quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
        sess8 = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    results = {"model": cfg["model"], "threads": args.threads, "cpu": platform.processor() or platform.machine(),
               "onnxruntime": ort.__version__, "torch": torch.__version__, "batches": {}}
    for b in args.batches:
        x = rng.integers(0, cfg["vocab_size"], size=(b, cfg["n_fields"]), dtype=np.int64)
        with torch.no_grad():
            p_torch = model(torch.from_numpy(x)).numpy()
        p_onnx = sess.run(None, {"x": x})[0]
        diff = float(np.max(np.abs(p_torch - p_onnx)))

        def run_torch(a):
            with torch.no_grad():
                return model(torch.from_numpy(a))

        def run_onnx(a):
            return sess.run(None, {"x": a})

        results["batches"][str(b)] = {"max_abs_diff_vs_torch": diff,
                                      "torch": bench(run_torch, x, args.iters, args.warmup),
                                      "onnxruntime": bench(run_onnx, x, args.iters, args.warmup)}
        if sess8 is not None:
            results["batches"][str(b)]["onnxruntime_int8"] = bench(lambda a: sess8.run(None, {"x": a}), x, args.iters, args.warmup)
        o = results["batches"][str(b)]["onnxruntime"]
        t_ = results["batches"][str(b)]["torch"]
        print(f"batch {b:>5}: onnxruntime p50={o['p50_ms']:.3f}ms p99={o['p99_ms']:.3f}ms | "
              f"torch p50={t_['p50_ms']:.3f}ms p99={t_['p99_ms']:.3f}ms | max diff {diff:.2e}")
    if sess8 is not None:
        int8 = {"fp32_mb": onnx_path.stat().st_size / 1e6, "int8_mb": (run / "model.int8.onnx").stat().st_size / 1e6}
        if (run / "test_x.npy").exists():
            xt = np.load(run / "test_x.npy").astype(np.int64)[:args.accuracy_rows]
            yt = np.load(run / "test_preds.npz")["y"][:args.accuracy_rows]

            def score(session):
                return np.concatenate([session.run(None, {"x": xt[i:i + 8192]})[0] for i in range(0, len(xt), 8192)])
            int8["fp32_auc"] = float(roc_auc_score(yt, score(sess)))
            int8["int8_auc"] = float(roc_auc_score(yt, score(sess8)))
            int8["auc_delta"] = int8["int8_auc"] - int8["fp32_auc"]
            int8["accuracy_rows"] = int(len(yt))
        results["int8"] = int8
        print(f"INT8: {int8['fp32_mb']:.1f} MB -> {int8['int8_mb']:.1f} MB" +
              (f", AUC {int8['fp32_auc']:.4f} -> {int8['int8_auc']:.4f}" if "int8_auc" in int8 else ""))
    (run / "serving.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
