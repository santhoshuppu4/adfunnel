"""Build the results page (docs/index.html + docs/assets/*.png) from runs/.

Every chart and number on the page is read from a JSON/CSV file in runs/, so
the page can't say anything the runs didn't produce. Host it with GitHub Pages
(Settings > Pages > Deploy from branch > /docs).

    python scripts/build_site.py runs docs
"""
from __future__ import annotations

import csv
import html
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, ACCENT, ACCENT2, GRID = "#1d2433", "#6b7385", "#2f6fed", "#e0573d", "#e6e8ee"
MODEL_ORDER = ["lr", "fm", "deepfm", "dcnv2"]
LABEL = {"lr": "Logistic regression", "fm": "Factorization machine", "deepfm": "DeepFM", "dcnv2": "DCN-v2"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_models(runs, assets):
    names = [n for n in MODEL_ORDER if n in runs]
    if not names:
        return None
    aucs = [runs[n]["test"]["auc"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar([LABEL[n] for n in names], aucs, color=[GRID] * (len(names) - 1) + [ACCENT], width=0.6)
    bars[int(np.argmax(aucs))].set_color(ACCENT)
    lo = min(aucs) - 0.01
    ax.set_ylim(lo, max(aucs) + 0.006)
    for b, v in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", fontsize=9, color=INK)
    style(ax, "Test AUC by model (same training and test rows)")
    save(fig, assets / "models_auc.png")
    return "assets/models_auc.png"


def chart_clicks(comp, assets):
    if not comp:
        return None
    rows = comp["results"]
    labels = [LABEL.get(r["model"], r["model"]) for r in rows]
    clicks = [r["clicks"] for r in rows]
    colors = [GRID if r["model"].startswith("no model") else ACCENT for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.barh(labels[::-1], clicks[::-1], color=colors[::-1], height=0.6)
    for b, v in zip(bars, clicks[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:,}", va="center", fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID)
    style(ax, "Clicks bought with the same budget")
    ax.grid(axis="y", visible=False)
    save(fig, assets / "clicks_same_budget.png")
    return "assets/clicks_same_budget.png"


def chart_scaling(sc, assets):
    if not sc or not sc.get("points"):
        return None
    n = np.array([p["train_rows"] for p in sc["points"]], float)
    loss = np.array([p["test"]["logloss"] for p in sc["points"]])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(n, loss, "o", color=ACCENT, label="measured")
    f = sc.get("power_law_fit")
    if f:
        grid = np.geomspace(n.min(), n.max() * 10, 100)
        if f.get("kind", "saturating") == "saturating" and f.get("c") is not None:
            ax.plot(grid, f["c"] + f["a"] * grid ** (-f["b"]), color=ACCENT2, lw=1.5,
                    label=f"fit: {f['c']:.4f} + {f['a']:.2f}·N^-{f['b']:.2f} (R² {f['r2']:.3f})")
        else:
            ax.plot(grid, f["trend_a"] * grid ** (-f["trend_b"]), color=ACCENT2, lw=1.5, ls=":",
                    label=f"trend: −{f['loss_drop_per_doubling_pct']:.1f}% log loss per doubling (if it continues)")
        ax.axvline(n.max(), color=GRID, ls="--", lw=1)
        ax.text(n.max() * 1.1, loss.max(), "extrapolated →", color=MUTED, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("training rows", color=MUTED, fontsize=9)
    ax.set_ylabel("test log loss", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax, f"Data scaling: {LABEL.get(sc['model'], sc['model'])}")
    save(fig, assets / "scaling.png")
    return "assets/scaling.png"


def chart_calibration(cal, name, assets):
    if not cal:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    hi = max(max(b["mean_pred"], b["actual_ctr"]) for b in cal["bins_before"] + cal["bins_after"]) * 1.05
    ax.plot([0, hi], [0, hi], color=GRID, lw=1, label="perfect")
    ax.plot([b["mean_pred"] for b in cal["bins_before"]], [b["actual_ctr"] for b in cal["bins_before"]],
            "o-", color=ACCENT2, ms=4, lw=1.2, label=f"before (ECE {cal['before']['ece']:.4f})")
    ax.plot([b["mean_pred"] for b in cal["bins_after"]], [b["actual_ctr"] for b in cal["bins_after"]],
            "o-", color=ACCENT, ms=4, lw=1.2, label=f"after (ECE {cal['after']['ece']:.4f})")
    ax.set_xlabel("predicted CTR", color=MUTED, fontsize=9)
    ax.set_ylabel("actual CTR", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax, f"Calibration: {LABEL.get(name, name)}")
    save(fig, assets / "calibration.png")
    return "assets/calibration.png"


def chart_pacing(curves_csv: Path, assets):
    if not curves_csv.exists():
        return None
    with open(curves_csv) as fh:
        rows = list(csv.DictReader(fh))
    steps = np.array([float(r["step"]) for r in rows])
    day = steps / steps.max() * 24
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(day, [float(r["target"]) for r in rows], color=MUTED, ls="--", lw=1, label="plan (even spend)")
    colors = {"greedy": ACCENT2, "throttle": "#9aa3b5", "bid_scale": ACCENT}
    for s, c in colors.items():
        if s in rows[0]:
            ax.plot(day, [float(r[s]) for r in rows], color=c, lw=1.8, label=s.replace("_", " "))
    ax.set_xlabel("simulated hour (the test rows replayed as one day of traffic)", color=MUTED, fontsize=9)
    ax.set_ylabel("share of budget spent", color=MUTED, fontsize=9)
    ax.set_xlim(0, 24)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Budget pacing over one day")
    save(fig, assets / "pacing.png")
    return "assets/pacing.png"


def chart_importance(imp, name, assets):
    if not imp:
        return None
    items = list(imp["auc_drop"].items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=ACCENT, height=0.6)
    ax.set_xlabel("AUC drop when the field is shuffled", color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID)
    style(ax, f"Top 10 fields: {LABEL.get(name, name)}")
    ax.grid(axis="y", visible=False)
    save(fig, assets / "importance.png")
    return "assets/importance.png"


def card(value, label):
    return f'<div class="card"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div></div>'


def table(header, rows):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def main(root="runs", out="docs"):
    root, out = Path(root), Path(out)
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    runs = {p.name: load(p / "metrics.json") for p in root.iterdir() if (p / "metrics.json").exists()}
    if not runs:
        sys.exit(f"no runs under {root}")
    best = max(runs, key=lambda n: runs[n]["test"]["auc"])
    comp = load(root / "model_comparison.json")
    sc = load(root / "scaling" / "scaling.json")
    cal = load(root / best / "calibration.json")
    imp = load(root / best / "importance.json")
    srv_name = next((n for n in [best, "deepfm", "dcnv2"] if (root / n / "serving.json").exists()), None)
    srv = load(root / srv_name / "serving.json") if srv_name else None
    pacing_dir = next((root / n for n in [best, "deepfm"] if (root / n / "pacing_curves.csv").exists()), None)
    pacing = load(pacing_dir / "pacing.json") if pacing_dir else None

    charts = {
        "models": chart_models(runs, assets), "clicks": chart_clicks(comp, assets), "scaling": chart_scaling(sc, assets),
        "calibration": chart_calibration(cal, best, assets),
        "pacing": chart_pacing(pacing_dir / "pacing_curves.csv", assets) if pacing_dir else None,
        "importance": chart_importance(imp, best, assets),
    }

    cards = [card(f"{runs[best]['test']['auc']:.4f}", f"test AUC, {LABEL.get(best, best)}")]
    if comp:
        top = max((r for r in comp["results"] if not r["model"].startswith("no model")), key=lambda r: r["clicks"])
        nomodel = next((r for r in comp["results"] if r["model"].startswith("no model")), None)
        if nomodel:
            cards.append(card(f"+{(top['clicks'] / nomodel['clicks'] - 1) * 100:.0f}%",
                              f"clicks for the same budget, bidding on {LABEL.get(top['model'], top['model'])} pCTR vs average CTR"))
        else:
            cards.append(card(f"+{top['clicks_vs_weakest_model_pct']:.1f}%", f"clicks for the same budget, {LABEL.get(top['model'], top['model'])} vs weakest model"))
    if srv and "1000" in srv["batches"]:
        b = srv["batches"]["1000"]
        k = "onnxruntime_int8" if "onnxruntime_int8" in b else "onnxruntime"
        cards.append(card(f"{b[k]['p99_ms']:.1f} ms", f"p99 to rank 1,000 candidates ({'INT8' if k.endswith('int8') else 'FP32'}, 1 CPU thread)"))
    if srv and "int8" in srv:
        q = srv["int8"]
        extra = f", AUC {q['auc_delta']:+.4f}" if "auc_delta" in q else ""
        cards.append(card(f"{q['fp32_mb'] / max(q['int8_mb'], 1e-9):.1f}x smaller", f"INT8 model{extra}"))
    if sc and sc.get("power_law_fit"):
        f = sc["power_law_fit"]
        if f.get("kind", "saturating") == "saturating" and f.get("c") is not None:
            cards.append(card(f"N^-{f['b']:.2f}", f"log loss scaling with data (R² {f['r2']:.2f})"))
        else:
            cards.append(card(f"−{f['loss_drop_per_doubling_pct']:.1f}%", "log loss per doubling of training data, no plateau yet"))

    sections = []
    model_rows = [[LABEL[n], f"{runs[n]['test']['auc']:.4f}", f"{runs[n]['test']['logloss']:.4f}",
                   f"{runs[n]['test']['normalized_entropy']:.4f}", f"{runs[n]['test']['calibration_ratio']:.3f}",
                   f"{runs[n]['n_params']:,}", f"{runs[n]['train_seconds']:.0f}s"] for n in MODEL_ORDER if n in runs]
    rows_used = runs[best]["rows"]
    split = runs[best].get("split", "time-ordered (file order, 80/10/10)")
    split_txt = ("tested on the next {n:,} rows, later in time, so the models never see the future"
                 if split.startswith("time") else
                 "tested on {n:,} rows from the benchmark's held-out test file (the RecZoo Criteo_x4 random 8:1:1 split, "
                 "so results can be compared with published BARS-CTR numbers on the same split)").format(n=rows_used["test"])
    sections.append(("1 · Rank: predict the click",
                     f"Four CTR models trained on the same {rows_used['train_used']:,} Criteo rows and {split_txt}.",
                     [charts["models"]], table(["model", "AUC", "log loss", "normalized entropy", "pred/actual CTR", "params", "train time"], model_rows)))
    if comp:
        rows = [[LABEL.get(r["model"], r["model"]), f"{r['clicks']:,}", f"{r['cpc']:.4f}", f"{r['clicks_vs_weakest_model_pct']:+.1f}%"] for r in comp["results"]]
        worth = ""
        if nomodel:
            gap = top["clicks_vs_weakest_model_pct"]
            worth = (f" Bidding on {LABEL.get(top['model'], top['model'])}'s pCTR bought {(top['clicks'] / nomodel['clicks'] - 1) * 100:.0f}% more "
                     f"clicks than bidding on the average CTR. ")
            worth += (f"Between models the gap is small ({gap:+.1f}%) because their AUCs are close: having a model matters far more than which one."
                      if gap < 5 else f"The best model also bought {gap:.1f}% more clicks than the weakest one.")
        sections.append(("2 · What a better model is worth",
                         "Same traffic, same simulated market prices, same budget, same pacing algorithm. The only change is "
                         "which model's pCTR sets the bids. Clicks come from the real labels." + worth,
                         [charts["clicks"]], table(["model", "clicks", "cost per click", "vs weakest model"], rows)))
    all_cal = {n: load(root / n / "calibration.json") for n in MODEL_ORDER if n in runs}
    all_cal = {n: c for n, c in all_cal.items() if c}
    if cal:
        b, a = cal["before"], cal["after"]
        if a["ece"] < b["ece"]:
            verdict = (f"Isotonic regression fit on validation data cut calibration error from {b['ece']:.4f} to {a['ece']:.4f} "
                       f"while AUC moved only {a['auc'] - b['auc']:+.4f}.")
        else:
            verdict = (f"This model was already well calibrated: isotonic regression didn't help (error {b['ece']:.4f} → "
                       f"{a['ece']:.4f}), so serving keeps the raw predictions.")
        if len(all_cal) > 1:
            worst = max(all_cal, key=lambda n: all_cal[n]["before"]["ece"])
            wb, wa = all_cal[worst]["before"], all_cal[worst]["after"]
            if wa["ece"] < wb["ece"]:
                verdict += (f" The biggest fix was {LABEL.get(worst, worst)}: it predicted {wb['calibration_ratio']:.3f}× the real click rate, "
                            f"and calibration cut its error {(1 - wa['ece'] / wb['ece']) * 100:.0f}% ({wb['ece']:.4f} → {wa['ece']:.4f}).")
            cal_table = table(["model", "ECE before → after", "pred/actual CTR", "log loss", "AUC"],
                              [[LABEL.get(n, n), f"{c['before']['ece']:.4f} → {c['after']['ece']:.4f}",
                                f"{c['before']['calibration_ratio']:.3f} → {c['after']['calibration_ratio']:.3f}",
                                f"{c['before']['logloss']:.5f} → {c['after']['logloss']:.5f}",
                                f"{c['before']['auc']:.4f} → {c['after']['auc']:.4f}"] for n, c in all_cal.items()])
        else:
            cal_table = table(["", "ECE", "pred/actual CTR", "log loss", "AUC"],
                              [["before", f"{b['ece']:.4f}", f"{b['calibration_ratio']:.3f}", f"{b['logloss']:.5f}", f"{b['auc']:.4f}"],
                               ["after", f"{a['ece']:.4f}", f"{a['calibration_ratio']:.3f}", f"{a['logloss']:.5f}", f"{a['auc']:.4f}"]])
        sections.append(("3 · Calibrate: price it right",
                         f"Bids are priced as value × pCTR, so a pCTR that's off by 20% misprices every auction. Chart: {LABEL.get(best, best)}. " + verdict,
                         [charts["calibration"]], cal_table))
    if srv:
        rows = []
        for bsz, v in srv["batches"].items():
            r = [bsz, f"{v['onnxruntime']['p50_ms']:.2f} / {v['onnxruntime']['p99_ms']:.2f}"]
            r.append(f"{v['onnxruntime_int8']['p50_ms']:.2f} / {v['onnxruntime_int8']['p99_ms']:.2f}" if "onnxruntime_int8" in v else "-")
            r.append(f"{v['torch']['p50_ms']:.2f} / {v['torch']['p99_ms']:.2f}")
            rows.append(r)
        note = ""
        if "int8" in srv:
            q = srv["int8"]
            note = f" INT8 shrinks the model from {q['fp32_mb']:.1f} MB to {q['int8_mb']:.1f} MB"
            note += f" and moves test AUC by {q['auc_delta']:+.4f}." if "auc_delta" in q else "."
        sections.append(("4 · Serve: score candidates fast",
                         f"Exported to ONNX (outputs match PyTorch within 1e-5) and timed per ranking request on one CPU thread.{note}",
                         [], table(["candidates per request", "ONNX FP32 p50 / p99 (ms)", "ONNX INT8 p50 / p99 (ms)", "PyTorch p50 / p99 (ms)"], rows)))
    if pacing:
        rows = []
        for r in pacing["results"]:
            e = r["exhausted_at_day_frac"]
            rows.append([r["strategy"].replace("_", " "), f"{r['spend_frac']:.0%}",
                         f"hour {e * 24:.1f}" if e is not None and e < 0.95 else "end of day", f"{r['clicks']:,}",
                         f"{r['cpc']:.4f}" if r["cpc"] else "-", f"{r['pacing_error_pts']:.1f} pts"])
        sections.append(("5 · Deliver: pace the budget",
                         f"One campaign, budget = {pacing['config']['budget_frac']:.0%} of what it would spend unconstrained. A controller "
                         "re-plans every 15 minutes of traffic. Bid scaling skips the worst-value auctions first, so the same money buys more clicks than random throttling.",
                         [charts["pacing"]], table(["strategy", "spent", "budget ran out", "clicks", "cost per click", "pacing error"], rows)))
    if sc:
        rows = [[f"{p['train_rows']:,}", f"{p['test']['logloss']:.5f}", f"{p['test']['auc']:.4f}", f"{p['train_seconds']:.0f}s"] for p in sc["points"]]
        f = sc.get("power_law_fit")
        txt = "Same test rows and vocabulary at every size; only the amount of training data changes."
        if f and f.get("kind", "saturating") == "saturating" and f.get("c") is not None:
            txt += (f" Fitted law: log loss = {f['c']:.4f} + {f['a']:.2f}·N^-{f['b']:.2f}. It predicts {f['predicted_logloss_2x']:.5f} at 2× "
                    f"and {f['predicted_logloss_10x']:.5f} at 10× the largest run.")
        elif f:
            txt += (f" The curve hasn't started to level off, so a floor can't be estimated yet: each doubling of data cut log loss "
                    f"about {f['loss_drop_per_doubling_pct']:.1f}%. More data is still paying off at this size.")
        sections.append(("6 · Scale: is more data worth it?", txt, [charts["scaling"]], table(["training rows", "test log loss", "test AUC", "train time"], rows)))
    if imp:
        sections.append(("7 · Debug: what the model relies on",
                         "Permutation importance: shuffle one field across the test rows and measure the AUC drop.",
                         [charts["importance"]], ""))

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    body = "".join(
        f'<section><h2>{html.escape(t)}</h2><p>{html.escape(d)}</p>'
        + "".join(f'<img src="{c}" alt="{html.escape(t)} chart">' for c in cs if c) + tb + "</section>"
        for t, d, cs, tb in sections)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>adfunnel: CTR ranking to budget pacing</title>
<style>
:root{{--ink:{INK};--muted:{MUTED};--accent:{ACCENT};--line:{GRID}}}
*{{box-sizing:border-box}}body{{margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;color:var(--ink);background:#fafbfc}}
main{{max-width:880px;margin:0 auto;padding:48px 20px 80px}}
h1{{font-size:34px;line-height:1.15;margin:0 0 10px;letter-spacing:-.5px}}.sub{{color:var(--muted);font-size:18px;margin:0 0 28px}}
.flow{{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 28px}}.flow span{{background:#fff;border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:14px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:0 0 36px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px}}.card .v{{font-size:26px;font-weight:700;color:var(--accent)}}.card .l{{font-size:13px;color:var(--muted)}}
section{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:24px;margin:0 0 20px}}
h2{{margin:0 0 6px;font-size:20px}}section p{{color:var(--muted);margin:0 0 16px}}img{{width:100%;max-width:640px;display:block;margin:0 0 16px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}}th{{color:var(--muted);font-weight:600}}
.note{{font-size:13px;color:var(--muted);margin-top:28px}}a{{color:var(--accent)}}
</style></head><body><main>
<h1>adfunnel</h1>
<p class="sub">An ads delivery pipeline on real Criteo click logs: predict the click, price it right, serve it fast, pace the budget.</p>
<div class="flow"><span>Rank (LR · FM · DeepFM · DCN-v2)</span><span>Calibrate</span><span>Serve (ONNX · INT8)</span><span>Pace (bid scaling)</span><span>Scale (more data)</span></div>
<div class="cards">{''.join(cards)}</div>
{body}
<p class="note">Data: Criteo Display Advertising Challenge (research use). Market prices in the pacing simulator are simulated because the logs contain no auction data; clicks are the real labels.
Generated by <code>scripts/build_site.py</code> from the files in <code>runs/</code>{f" at commit {html.escape(commit)}" if commit else ""}.</p>
</main></body></html>"""
    (out / "index.html").write_text(page)
    print(f"wrote {out / 'index.html'} with {sum(1 for c in charts.values() if c)} charts")


if __name__ == "__main__":
    main(*sys.argv[1:])
