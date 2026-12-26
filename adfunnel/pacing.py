"""Budget pacing simulator: replay a day of traffic for one campaign.

Setup (stated plainly, because the market side is simulated):
  * Impressions arrive in the test set's row order. Each has the model's pCTR
    and the real click label from the log. (With a time-ordered split this is a
    real stretch of traffic; with a shuffled benchmark split it's a traffic
    stream with no time-of-day pattern.)
  * The campaign values a click at V = 1, so its truthful bid is V x pCTR.
  * The highest competing bid per impression is drawn from a log-normal
    "market price" distribution (seeded). Criteo logs contain no auction data,
    so this part is synthetic; the clicks are real.
  * Second-price auction: win if our bid beats the market price, pay that price.
  * Daily budget = ``budget_frac`` x what the campaign would spend bidding on
    everything with no budget limit.
  * The day is split into ``n_steps`` equal slices of traffic. A controller sees
    each slice's spend and adjusts for the next one, aiming to spend
    remaining budget / remaining slices.

Strategies
  greedy       bid truthfully until the money runs out (no pacing)
  throttle     enter each auction with probability r, adjusted every slice
  bid_scale    enter every auction but bid m x V x pCTR, adjusted every slice.
               Lower bids drop the cheapest-value auctions first, so the same
               budget buys more clicks than random throttling.
  bid_scale_no_model  bid_scale with every pCTR replaced by the average CTR:
               shows how much of the gain comes from the ranking model.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

STRATEGIES = ["greedy", "throttle", "bid_scale", "bid_scale_no_model"]


@dataclass
class PacingConfig:
    budget_frac: float = 0.25
    n_steps: int = 96
    value_per_click: float = 1.0
    price_sigma: float = 0.7
    price_scale: float = 1.0  # market-price median = price_scale x median bid
    damping: float = 0.5  # exponent on the correction ratio (0 = no control, 1 = full jump)
    min_control: float = 0.01
    max_bid_scale: float = 3.0
    seed: int = 7


def market_prices(p: np.ndarray, cfg: PacingConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    median = cfg.price_scale * cfg.value_per_click * float(np.median(p))
    return median * np.exp(cfg.price_sigma * rng.standard_normal(len(p)))


def unconstrained_spend(p: np.ndarray, prices: np.ndarray, cfg: PacingConfig) -> float:
    bids = cfg.value_per_click * p
    return float(prices[bids > prices].sum())


def simulate(p: np.ndarray, y: np.ndarray, strategy: str, cfg: PacingConfig, prices: np.ndarray | None = None,
             budget: float | None = None) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    prices = market_prices(p, cfg) if prices is None else prices
    if budget is None:
        budget = cfg.budget_frac * unconstrained_spend(p, prices, cfg)
    score = np.full_like(p, p.mean()) if strategy == "bid_scale_no_model" else p
    rng = np.random.default_rng(cfg.seed + 1)

    slices = np.array_split(np.arange(len(p)), cfg.n_steps)
    control = cfg.budget_frac if strategy == "throttle" else 1.0
    spent = won = clicks = 0.0
    curve, exhausted_at = [], None

    for t, idx in enumerate(slices):
        remaining = budget - spent
        desired = remaining / (cfg.n_steps - t)
        if remaining <= 0:
            curve.append(spent / budget)
            continue
        bids = cfg.value_per_click * score[idx]
        if strategy in ("bid_scale", "bid_scale_no_model"):
            bids = bids * control
        win = bids > prices[idx]
        if strategy == "throttle":
            win &= rng.random(len(idx)) < control
        cost = np.where(win, prices[idx], 0.0)
        # Hard cap: stop serving the moment the budget would be exceeded.
        cum = np.cumsum(cost)
        allowed = cum <= remaining
        if not allowed.all() and exhausted_at is None:
            exhausted_at = (t + allowed.mean()) / cfg.n_steps
        win &= allowed
        step_spend = float(cost[win].sum())
        spent += step_spend
        won += float(win.sum())
        clicks += float(y[idx][win].sum())
        curve.append(spent / budget)

        if strategy != "greedy":
            ratio = desired / max(step_spend, 1e-12)
            hi = 1.0 if strategy == "throttle" else cfg.max_bid_scale
            control = float(np.clip(control * ratio ** cfg.damping, cfg.min_control, hi))

    target = np.arange(1, cfg.n_steps + 1) / cfg.n_steps
    return {
        "strategy": strategy,
        "budget": budget,
        "spend_frac": spent / budget,
        "exhausted_at_day_frac": exhausted_at,
        "impressions_won": int(won),
        "clicks": int(clicks),
        "cpc": spent / clicks if clicks else None,
        "ctr_won": clicks / won if won else None,
        "pacing_error_pts": float(np.mean(np.abs(np.asarray(curve) - target)) * 100),
        "curve": curve,
    }


def compare_models(runs: list[Path], cfg: PacingConfig, strategy: str = "bid_scale") -> dict:
    """Same traffic, same market prices, same budget: only the pCTR model changes.

    Turns offline model quality into an advertiser outcome: clicks bought for a
    fixed budget. Market prices and the budget are set from the first run.
    """
    preds = [np.load(Path(r) / "test_preds.npz") for r in runs]
    y = preds[0]["y"]
    for r, z in zip(runs, preds):
        if len(z["y"]) != len(y) or not np.array_equal(z["y"], y):
            raise ValueError(f"{r} was evaluated on different test rows; train all models with the same --max-rows")
    ref = preds[0]["p"]
    prices = market_prices(ref, cfg)
    budget = cfg.budget_frac * unconstrained_spend(ref, prices, cfg)
    rows = []
    for r, z in zip(runs, preds):
        res = simulate(z["p"], y, strategy, cfg, prices, budget)
        rows.append({"model": Path(r).name, **{k: v for k, v in res.items() if k != "curve"}})
    base = simulate(ref, y, "bid_scale_no_model", cfg, prices, budget)
    rows.append({"model": "no model (average CTR)", **{k: v for k, v in base.items() if k != "curve"}})
    worst = min(x["clicks"] for x in rows[:-1]) or 1
    for x in rows:
        x["clicks_vs_weakest_model_pct"] = 100.0 * (x["clicks"] / worst - 1)
    return {"strategy": strategy, "budget": budget, "config": asdict(cfg), "results": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay test traffic through pacing strategies.")
    ap.add_argument("--preds", help="test_preds.npz written by adfunnel.train")
    ap.add_argument("--compare", nargs="+", help="run folders to compare under one budget (e.g. runs/lr runs/dcnv2)")
    ap.add_argument("--out", default=None, help="folder for pacing.json and pacing_curves.csv")
    for f, v in asdict(PacingConfig()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args(argv)
    cfg = PacingConfig(**{f: getattr(args, f) for f in asdict(PacingConfig())})

    if args.compare:
        res = compare_models([Path(r) for r in args.compare], cfg)
        print(f"Same traffic, prices and budget ({cfg.budget_frac:.0%} of unconstrained spend), bid-scale pacing:")
        print(f"{'model':<26}{'clicks':>9}{'CPC':>10}{'vs weakest':>12}")
        for x in res["results"]:
            print(f"{x['model']:<26}{x['clicks']:>9}{x['cpc']:>10.4f}{x['clicks_vs_weakest_model_pct']:>+11.1f}%")
        out = Path(args.out or Path(args.compare[0]).parent)
        out.mkdir(parents=True, exist_ok=True)
        (out / "model_comparison.json").write_text(json.dumps(res, indent=2))
        return res
    if not args.preds:
        ap.error("give --preds or --compare")

    z = np.load(args.preds)
    p, y = z["p"], z["y"]
    prices = market_prices(p, cfg)
    results = [simulate(p, y, s, cfg, prices) for s in STRATEGIES]

    print(f"{len(p):,} impressions, budget = {cfg.budget_frac:.0%} of unconstrained spend, {cfg.n_steps} control steps")
    print(f"{'strategy':<20}{'spent':>8}{'ran out at':>12}{'clicks':>9}{'CPC':>10}{'pacing err':>12}")
    for r in results:
        e = r["exhausted_at_day_frac"]
        ran_out = f"{e:.0%}" if e is not None and e < 0.95 else "end"
        cpc = f"{r['cpc']:.4f}" if r["cpc"] else "-"
        print(f"{r['strategy']:<20}{r['spend_frac']:>8.1%}{ran_out:>12}{r['clicks']:>9}{cpc:>10}{r['pacing_error_pts']:>10.1f}pt")

    out = Path(args.out) if args.out else Path(args.preds).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "pacing.json").write_text(json.dumps({"config": asdict(cfg), "results": [
        {k: v for k, v in r.items() if k != "curve"} for r in results]}, indent=2))
    with open(out / "pacing_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "target"] + [r["strategy"] for r in results])
        for t in range(cfg.n_steps):
            w.writerow([t + 1, (t + 1) / cfg.n_steps] + [f"{r['curve'][t]:.4f}" for r in results])
    return results


if __name__ == "__main__":
    main()
