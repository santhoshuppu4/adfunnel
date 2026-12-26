import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from adfunnel import metrics, pacing  # noqa: E402
from adfunnel.data import (MISSING_INT, N_FIELDS, Vocab, build_splits, detect_format,  # noqa: E402
                           negative_downsample, read_raw_keys, time_split, transform_int)
from adfunnel.models import FMInteraction, build_model  # noqa: E402
import make_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "synthetic.txt"
    make_synthetic.write(str(path), rows=30_000, seed=1)
    return path


# ---------- data ----------

def test_transform_int_matches_criteo_rule():
    out = transform_int(np.array([np.nan, -1, 0, 2, 3, 100]))
    assert out.tolist() == [MISSING_INT, -1, 0, 2, int(np.floor(np.log(3) ** 2)), int(np.floor(np.log(100) ** 2))]


def test_detects_kaggle_and_header_csv(tmp_path, synth):
    assert detect_format(synth) == "kaggle"
    csv = tmp_path / "x.csv"
    cols = ["Label"] + [f"I{i}" for i in range(1, 14)] + [f"C{i}" for i in range(1, 27)]
    csv.write_text(",".join(cols) + "\n" + ",".join(["1"] + ["5"] * 13 + ["abc"] * 26) + "\n")
    assert detect_format(csv) == "csv"
    y, k = read_raw_keys(csv)
    assert y.tolist() == [1] and k.shape == (1, N_FIELDS)


def test_same_token_same_id_and_rare_tokens_share_oov():
    keys = np.array([[5, 9], [5, 9], [5, 8], [7, 9]], dtype=np.uint64)
    v = Vocab.fit(keys, min_count=2)
    ids = v.transform(keys)
    assert ids[0, 0] == ids[1, 0] == ids[2, 0]          # token 5 kept
    assert ids[3, 0] == v.offsets[0]                    # token 7 is rare -> field 0 OOV
    assert ids[2, 1] == v.offsets[1]                    # token 8 is rare -> field 1 OOV
    unseen = v.transform(np.array([[123, 456]], dtype=np.uint64))
    assert unseen.tolist() == [[v.offsets[0], v.offsets[1]]]
    assert ids.max() < v.size


def test_fields_never_share_ids(synth):
    s = build_splits(synth, min_count=3)
    for j in range(N_FIELDS - 1):
        assert s.x_train[:, j].max() < s.vocab.offsets[j + 1]


def test_time_split_keeps_order():
    tr, va, te = time_split(100, 0.1, 0.1)
    assert (tr.stop, va.start, va.stop, te.start, te.stop) == (80, 80, 90, 90, 100)


def test_vocab_roundtrip(tmp_path, synth):
    s = build_splits(synth, min_count=3)
    s.vocab.save(tmp_path / "v.npz")
    v2 = Vocab.load(tmp_path / "v.npz")
    assert v2.size == s.vocab.size


def test_negative_downsample_keeps_all_positives():
    y = np.array([1] * 50 + [0] * 950)
    x = np.arange(1000)[:, None]
    _, ys = negative_downsample(x, y, 0.1, seed=0)
    assert ys.sum() == 50 and 50 < (ys == 0).sum() < 160


# ---------- models ----------

@pytest.mark.parametrize("name", ["lr", "fm", "deepfm", "dcnv2"])
def test_models_output_one_logit_per_row(name):
    m = build_model(name, vocab_size=1000, n_fields=N_FIELDS, embed_dim=8, hidden=(16, 8), dropout=0.0)
    x = torch.randint(0, 1000, (32, N_FIELDS))
    assert m(x).shape == (32,)


def test_fm_trick_equals_pairwise_sum():
    e = torch.randn(4, 5, 3)
    brute = sum((e[:, i] * e[:, j]).sum(1) for i in range(5) for j in range(i + 1, 5))
    assert torch.allclose(FMInteraction()(e), brute, atol=1e-5)


# ---------- metrics ----------

def test_downsampling_correction_inverts_the_bias():
    true_p = np.array([0.01, 0.1, 0.5])
    w = 0.2
    biased = true_p / (true_p + (1 - true_p) * w)  # what a model trained on the sample predicts
    assert np.allclose(metrics.correct_downsampling(biased, w), true_p)


def test_base_rate_predictor_has_ne_one_and_calibration_one():
    y = np.array([1, 0, 0, 0] * 50)
    p = np.full(len(y), 0.25)
    assert metrics.normalized_entropy(y, p) == pytest.approx(1.0)
    assert metrics.calibration_ratio(y, p) == pytest.approx(1.0)


def test_ece_is_zero_when_bins_match():
    y = np.array([0, 0, 0, 1] * 10 + [1, 1, 1, 0] * 10)
    p = np.array([0.25] * 40 + [0.75] * 40)
    assert metrics.expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.0)


# ---------- training smoke ----------

def test_deepfm_learns_signal(tmp_path, synth):
    from adfunnel.train import parse_args, train
    args = parse_args(["--data", str(synth), "--model", "deepfm", "--epochs", "2", "--min-count", "3",
                       "--hidden", "32", "16", "--batch-size", "512", "--out", str(tmp_path), "--threads", "1"])
    m = train(args)
    assert m["test"]["auc"] > 0.7
    assert 0.8 < m["test"]["calibration_ratio"] < 1.25
    assert (tmp_path / "deepfm" / "test_preds.npz").exists()
    cfg = json.loads((tmp_path / "deepfm" / "config.json").read_text())
    assert cfg["vocab_size"] > 0


def test_onnx_export_matches_torch(tmp_path, synth):
    from adfunnel import serve_bench
    from adfunnel.train import parse_args, train
    train(parse_args(["--data", str(synth), "--model", "fm", "--epochs", "1", "--min-count", "3",
                      "--out", str(tmp_path), "--threads", "1"]))
    r = serve_bench.main(["--run", str(tmp_path / "fm"), "--batches", "1", "64", "--iters", "5", "--warmup", "1"])
    for b in r["batches"].values():
        assert b["max_abs_diff_vs_torch"] < 1e-5


# ---------- pacing ----------

def _preds(n=20_000, seed=3):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 20, size=n)
    y = (rng.random(n) < p).astype(int)
    return p, y


def test_no_strategy_overspends():
    p, y = _preds()
    cfg = pacing.PacingConfig()
    for s in pacing.STRATEGIES:
        r = pacing.simulate(p, y, s, cfg)
        assert r["spend_frac"] <= 1.0 + 1e-9


def test_greedy_runs_out_early_and_paced_strategies_do_not():
    p, y = _preds()
    cfg = pacing.PacingConfig(budget_frac=0.25)
    greedy = pacing.simulate(p, y, "greedy", cfg)
    assert greedy["exhausted_at_day_frac"] < 0.5
    for s in ("throttle", "bid_scale"):
        r = pacing.simulate(p, y, s, cfg)
        assert r["spend_frac"] > 0.9
        assert r["pacing_error_pts"] < greedy["pacing_error_pts"]


def test_bid_scaling_buys_more_clicks_than_throttling():
    p, y = _preds()
    cfg = pacing.PacingConfig()
    prices = pacing.market_prices(p, cfg)
    throttle = pacing.simulate(p, y, "throttle", cfg, prices)
    scale = pacing.simulate(p, y, "bid_scale", cfg, prices)
    assert scale["clicks"] > throttle["clicks"]


# ---------- upgrades: scaling, calibration, model comparison, INT8, site ----------

def test_power_law_fit_recovers_known_curve():
    from adfunnel.scaling import fit_power_law, power_law
    n = np.array([1e5, 2e5, 4e5, 8e5, 1.6e6])
    f = fit_power_law(n, power_law(n, 3.0, 0.35, 0.44))
    assert f["b"] == pytest.approx(0.35, rel=0.05)
    assert f["c"] == pytest.approx(0.44, rel=0.02)
    assert f["predicted_logloss_10x"] < power_law(1.6e6, 3.0, 0.35, 0.44)


def test_isotonic_fixes_a_miscalibrated_model(tmp_path):
    from adfunnel.calibrate import calibrate
    rng = np.random.default_rng(0)
    true_p = rng.beta(2, 12, size=40_000)
    y = (rng.random(len(true_p)) < true_p).astype(int)
    over = np.clip(true_p * 1.8, 0, 0.99)  # model overpredicts CTR by 80%
    np.savez(tmp_path / "val_preds.npz", p=over[:20_000], y=y[:20_000])
    np.savez(tmp_path / "test_preds.npz", p=over[20_000:], y=y[20_000:])
    r = calibrate(tmp_path)
    assert r["after"]["ece"] < r["before"]["ece"] / 3
    assert abs(r["after"]["calibration_ratio"] - 1) < 0.05
    assert abs(r["after"]["auc"] - r["before"]["auc"]) < 0.01


def test_model_comparison_uses_one_budget_and_rewards_better_models(tmp_path):
    rng = np.random.default_rng(1)
    true_p = rng.beta(2, 20, size=30_000)
    y = (rng.random(len(true_p)) < true_p).astype(int)
    good = true_p
    noisy = np.clip(true_p * np.exp(rng.normal(0, 0.8, len(true_p))), 1e-4, 0.99)
    for name, p in [("noisy", noisy), ("good", good)]:
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "test_preds.npz", p=p, y=y)
    res = pacing.compare_models([tmp_path / "noisy", tmp_path / "good"], pacing.PacingConfig())
    by = {r["model"]: r for r in res["results"]}
    assert by["good"]["budget"] == by["noisy"]["budget"] == res["budget"]
    assert by["good"]["clicks"] > by["noisy"]["clicks"]


def test_full_pipeline_outputs_and_site(tmp_path, synth):
    from adfunnel import serve_bench
    from adfunnel.calibrate import calibrate
    from adfunnel.importance import permutation_importance
    from adfunnel.train import parse_args, train
    import build_site
    runs = tmp_path / "runs"
    for m in ("lr", "deepfm"):
        train(parse_args(["--data", str(synth), "--model", m, "--epochs", "1", "--min-count", "3", "--hidden", "16",
                          "--batch-size", "512", "--out", str(runs), "--threads", "1"]))
        calibrate(runs / m)
    s = serve_bench.main(["--run", str(runs / "deepfm"), "--batches", "1", "100", "--iters", "5", "--warmup", "1"])
    assert s["int8"]["int8_mb"] < s["int8"]["fp32_mb"]
    assert abs(s["int8"]["auc_delta"]) < 0.02
    pacing.main(["--preds", str(runs / "deepfm" / "test_preds.npz")])
    pacing.main(["--compare", str(runs / "lr"), str(runs / "deepfm"), "--out", str(runs)])
    imp = permutation_importance(runs / "deepfm", max_rows=3000, repeats=1)
    assert len(imp["auc_drop"]) == N_FIELDS
    build_site.main(str(runs), str(tmp_path / "docs"))
    page = (tmp_path / "docs" / "index.html").read_text()
    assert "Rank: predict the click" in page and "same budget" in page
    assert (tmp_path / "docs" / "assets" / "models_auc.png").exists()


def _write_csv_split(path, y, rows_tsv):
    cols = ["Label"] + [f"I{i}" for i in range(1, 14)] + [f"C{i}" for i in range(1, 27)]
    with open(path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for line in rows_tsv:
            fh.write(line.replace("\t", ",") + "\n")


def test_separate_benchmark_files_are_used_as_given(tmp_path, synth):
    from adfunnel.train import parse_args, train
    lines = Path(synth).read_text().splitlines()
    _write_csv_split(tmp_path / "train.csv", None, lines[:20_000])
    _write_csv_split(tmp_path / "valid.csv", None, lines[20_000:25_000])
    _write_csv_split(tmp_path / "test.csv", None, lines[25_000:30_000])
    m = train(parse_args(["--data", str(tmp_path / "train.csv"), "--val-data", str(tmp_path / "valid.csv"),
                          "--test-data", str(tmp_path / "test.csv"), "--model", "fm", "--epochs", "1",
                          "--min-count", "3", "--batch-size", "512", "--out", str(tmp_path / "runs"), "--threads", "1"]))
    assert m["rows"] == {"train": 20_000, "train_used": 20_000, "val": 5_000, "test": 5_000}
    assert m["split"].startswith("random")


def test_scaling_fit_refuses_an_implausible_floor():
    from adfunnel.scaling import fit_power_law
    # Real-looking points that haven't levelled off (from a 250K-2M Criteo run).
    f = fit_power_law([250_000, 500_000, 1_000_000, 2_000_000], [0.47584, 0.46993, 0.46565, 0.45689])
    assert f["kind"] == "no plateau visible" and f["c"] is None
    assert 0.5 < f["loss_drop_per_doubling_pct"] < 3


def test_refit_rewrites_scaling_json(tmp_path):
    from adfunnel.scaling import refit
    pts = [{"train_rows": n, "test": {"logloss": l, "auc": 0.7}} for n, l in
           [(250_000, 0.47584), (500_000, 0.46993), (1_000_000, 0.46565), (2_000_000, 0.45689)]]
    p = tmp_path / "scaling.json"
    p.write_text(json.dumps({"model": "deepfm", "points": pts, "power_law_fit": {"c": 0.0075}}))
    refit(p)
    assert json.loads(p.read_text())["power_law_fit"]["kind"] == "no plateau visible"
