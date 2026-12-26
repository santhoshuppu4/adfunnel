"""Print markdown tables from runs/*/ so every number in BENCHMARKS.md traces to a file.

    python scripts/report.py runs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(root: str = "runs"):
    runs = sorted(p for p in Path(root).iterdir() if (p / "metrics.json").exists())
    if not runs:
        sys.exit(f"no runs with metrics.json under {root}")

    split = json.loads((runs[0] / "metrics.json").read_text()).get("split", "time-ordered (file order, 80/10/10)")
    print(f"### Ranking quality (split: {split})\n")
    print("| model | rows used (train/val/test) | test AUC | log loss | normalized entropy | calibration (pred/actual CTR) | params | train time |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        m = json.loads((r / "metrics.json").read_text())
        t, rows = m["test"], m["rows"]
        print(f"| {r.name} | {rows['train_used']:,} / {rows['val']:,} / {rows['test']:,} | {t['auc']:.4f} | "
              f"{t['logloss']:.4f} | {t['normalized_entropy']:.4f} | {t['calibration_ratio']:.3f} | "
              f"{m['n_params']:,} | {m['train_seconds']:.0f}s |")

    served = [r for r in runs if (r / "serving.json").exists()]
    if served:
        print("\n### Serving latency per ranking request (ONNX Runtime vs PyTorch, CPU)\n")
        print("| model | candidates | ORT p50 | ORT p99 | PyTorch p50 | PyTorch p99 | ORT candidates/s | max diff |")
        print("|---|---|---|---|---|---|---|---|")
        for r in served:
            s = json.loads((r / "serving.json").read_text())
            for b, v in s["batches"].items():
                o, t = v["onnxruntime"], v["torch"]
                print(f"| {r.name} ({s['threads']} thread) | {b} | {o['p50_ms']:.3f} ms | {o['p99_ms']:.3f} ms | "
                      f"{t['p50_ms']:.3f} ms | {t['p99_ms']:.3f} ms | {o['candidates_per_sec']:,.0f} | {v['max_abs_diff_vs_torch']:.1e} |")

    for r in runs:
        cal = r / "calibration.json"
        if cal.exists():
            c = json.loads(cal.read_text())
            b, a = c["before"], c["after"]
            print(f"\n- **Calibration ({r.name}, isotonic on validation):** ECE {b['ece']:.4f} → {a['ece']:.4f}, "
                  f"pred/actual CTR {b['calibration_ratio']:.3f} → {a['calibration_ratio']:.3f}, "
                  f"log loss {b['logloss']:.5f} → {a['logloss']:.5f}, AUC {b['auc']:.4f} → {a['auc']:.4f}")

    for r in served:
        s = json.loads((r / "serving.json").read_text())
        if "int8" in s:
            q = s["int8"]
            line = f"\n- **INT8 ({r.name}):** model {q['fp32_mb']:.1f} MB → {q['int8_mb']:.1f} MB"
            if "auc_delta" in q:
                line += f", test AUC {q['fp32_auc']:.4f} → {q['int8_auc']:.4f} ({q['auc_delta']:+.4f}) on {q['accuracy_rows']:,} rows"
            print(line)
            for b, v in s["batches"].items():
                if "onnxruntime_int8" in v:
                    print(f"  - {b} candidates: INT8 p50 {v['onnxruntime_int8']['p50_ms']:.3f} ms, p99 {v['onnxruntime_int8']['p99_ms']:.3f} ms")

    comp = Path(root) / "model_comparison.json"
    if comp.exists():
        c = json.loads(comp.read_text())
        print(f"\n### Same traffic, prices and budget; only the model changes (bid-scale pacing, simulated market prices)\n")
        print("| model | clicks | cost per click | clicks vs weakest model |")
        print("|---|---|---|---|")
        for x in c["results"]:
            print(f"| {x['model']} | {x['clicks']:,} | {x['cpc']:.4f} | {x['clicks_vs_weakest_model_pct']:+.1f}% |")

    sc = Path(root) / "scaling" / "scaling.json"
    if sc.exists():
        c = json.loads(sc.read_text())
        print(f"\n### Data scaling ({c['model']}, fixed {c['test_rows']:,}-row test set)\n")
        print("| training rows | test log loss | test AUC | train time |")
        print("|---|---|---|---|")
        for pnt in c["points"]:
            print(f"| {pnt['train_rows']:,} | {pnt['test']['logloss']:.5f} | {pnt['test']['auc']:.4f} | {pnt['train_seconds']:.0f}s |")
        f = c.get("power_law_fit")
        if f and f.get("kind", "saturating") == "saturating" and f.get("c") is not None:
            print(f"\nFit: log loss = {f['c']:.4f} + {f['a']:.3f}·N^-{f['b']:.3f} (R² {f['r2']:.3f}); "
                  f"predicted {f['predicted_logloss_2x']:.5f} at 2× and {f['predicted_logloss_10x']:.5f} at 10× data.")
        elif f:
            print(f"\nNo plateau visible in this range: log loss falls {f['loss_drop_per_doubling_pct']:.2f}% per doubling of "
                  f"training data (log-log fit R² {f['trend_r2']:.3f}). If the trend continues: {f['predicted_logloss_2x']:.5f} "
                  f"at 2× and {f['predicted_logloss_10x']:.5f} at 10× data.")

    for r in runs:
        imp = r / "importance.json"
        if imp.exists():
            c = json.loads(imp.read_text())
            top = list(c["auc_drop"].items())[:5]
            print(f"\n- **Top fields ({r.name}, permutation importance):** " + ", ".join(f"{k} (AUC −{v:.4f})" for k, v in top))

    paced = [r for r in runs if (r / "pacing.json").exists()]
    for r in paced:
        pj = json.loads((r / "pacing.json").read_text())
        c = pj["config"]
        print(f"\n### Budget pacing on {r.name}'s test predictions "
              f"(budget {c['budget_frac']:.0%} of unconstrained spend, {c['n_steps']} control steps, simulated market prices)\n")
        print("| strategy | budget spent | ran out at | clicks | cost per click | pacing error |")
        print("|---|---|---|---|---|---|")
        for x in pj["results"]:
            e = x["exhausted_at_day_frac"]
            ran = f"{e:.0%} of day" if e is not None and e < 0.95 else "end of day (on plan)"
            cpc = f"{x['cpc']:.4f}" if x["cpc"] else "-"
            print(f"| {x['strategy']} | {x['spend_frac']:.1%} | {ran} | {x['clicks']:,} | {cpc} | {x['pacing_error_pts']:.1f} pts |")


if __name__ == "__main__":
    main(*sys.argv[1:])
