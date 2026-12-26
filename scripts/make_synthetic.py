"""Write a synthetic click log in the Criteo Kaggle format (TSV, no header).

Clicks come from a hidden logistic model with per-token effects and one
pairwise interaction, so a CTR model has real signal to learn. Used for tests
and CI only; real results must come from the real Criteo data.

    python scripts/make_synthetic.py --rows 200000 --out data/synthetic.txt
"""
from __future__ import annotations

import argparse

import numpy as np


def make(rows: int, seed: int = 0, base_ctr: float = 0.2):
    rng = np.random.default_rng(seed)
    n_cat, card = 26, 200
    # Zipf-ish token popularity, like real categorical features.
    probs = 1.0 / np.arange(1, card + 1) ** 1.1
    probs /= probs.sum()
    cats = rng.choice(card, size=(rows, n_cat), p=probs)
    effects = rng.normal(0, 0.6, size=(n_cat, card))
    effects[6:] *= 0.15  # only the first few fields matter much
    inter = rng.normal(0, 0.8, size=(card, card))  # C1 x C2 interaction
    ints = rng.poisson(lam=rng.uniform(0.5, 30, size=13), size=(rows, 13)).astype(float)
    ints[rng.random(ints.shape) < 0.2] = np.nan  # missing values, like Criteo
    logit = np.log(base_ctr / (1 - base_ctr)) + effects[np.arange(n_cat), cats].sum(1)
    logit += 0.5 * inter[cats[:, 0], cats[:, 1]] + 0.03 * np.nan_to_num(ints[:, 0])
    y = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    return y, ints, cats


def write(path: str, rows: int, seed: int = 0):
    y, ints, cats = make(rows, seed)
    with open(path, "w") as fh:
        for i in range(rows):
            iv = ["" if np.isnan(v) else str(int(v)) for v in ints[i]]
            cv = [f"{(j * 7919 + c * 104729) & 0xFFFFFFFF:08x}" if c != 0 or j % 5 else "" for j, c in enumerate(cats[i])]
            fh.write("\t".join([str(y[i])] + iv + cv) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--out", default="data/synthetic.txt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write(a.out, a.rows, a.seed)
    print(f"wrote {a.rows:,} rows to {a.out}")
