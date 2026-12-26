# Benchmarks

Every number here comes from one run of `scripts/run_all.sh` on real Criteo data
(the output of `python scripts/report.py runs`, run on 2026-12-25). If a number isn't
in a file under `runs/`, it doesn't go on a resume.

**Data:** [RecZoo Criteo_x4](https://huggingface.co/datasets/reczoo/Criteo_x4) (Criteo Display
Advertising Challenge, 39 features: 13 numeric, 26 categorical). Its own random 8:1:1
train/validation/test files, so AUC is comparable with published BARS-CTR numbers.
I used the first 2,000,000 training rows and the first 250,000 rows of validation and test.
Vocabulary: 113,977 ids (min count 10, fit on training rows only).
**Machine:** laptop CPU under WSL2 (Ubuntu), no GPU. Serving benchmarks use 1 thread.
**Command:** `bash scripts/run_all.sh data/train_2m.csv 2000000 data/valid_250k.csv data/test_250k.csv`

## Ranking quality

| model | test AUC | log loss | normalized entropy | calibration (pred/actual CTR) | params | train time |
|---|---|---|---|---|---|---|
| logistic regression | 0.7833 | 0.4613 | 0.8184 | 1.017 | 113,978 | 163s |
| FM | 0.7860 | 0.4593 | 0.8149 | 1.017 | 1,937,610 | 434s |
| **DeepFM** | **0.7897** | **0.4557** | **0.8086** | 0.998 | 2,130,635 | 1023s |
| DCN-v2 | 0.7891 | 0.4566 | 0.8102 | 1.057 | 3,187,281 | 4651s |

Every model except LR reached its best validation log loss after 2 epochs and got worse
on the third, which early stopping caught. This one-epoch-ish overfitting is a known
pattern in CTR models with large embedding tables.

For reference, published DeepFM results on random Criteo splits trained on the full data
(~36M training rows) are around 0.80–0.81 AUC. This run uses about 5% of that data; the
scaling study below shows the gap still closing as data grows.

## Calibration (isotonic regression, fit on validation, applied to test)

| model | ECE before → after | pred/actual CTR | log loss | AUC |
|---|---|---|---|---|
| LR | 0.0102 → 0.0034 | 1.017 → 1.000 | 0.46126 → 0.46094 | 0.7833 → 0.7831 |
| FM | 0.0099 → 0.0038 | 1.017 → 1.000 | 0.45929 → 0.45859 | 0.7860 → 0.7859 |
| DeepFM | 0.0065 → 0.0029 | 0.998 → 1.000 | 0.45574 → 0.45561 | 0.7897 → 0.7896 |
| DCN-v2 | 0.0153 → 0.0028 (−82%) | 1.057 → 1.000 | 0.45662 → 0.45594 | 0.7891 → 0.7890 |

DCN-v2 overpredicted clicks by 5.7%. In bidding, that means overpaying by about that much,
so calibration matters even when AUC doesn't move.

## Serving (DeepFM, ONNX Runtime vs PyTorch, CPU, 1 thread)

| candidates per request | ORT p50 | ORT p99 | PyTorch p50 | PyTorch p99 | INT8 ORT p50 | INT8 ORT p99 |
|---|---|---|---|---|---|---|
| 1 | 0.040 ms | 0.133 ms | 0.117 ms | 0.476 ms | 0.028 ms | 0.096 ms |
| 100 | 0.788 ms | 1.754 ms | 0.969 ms | 2.009 ms | 0.418 ms | 0.778 ms |
| 1,000 | 9.507 ms | 17.775 ms | 10.012 ms | 18.012 ms | 5.227 ms | 10.339 ms |

- ONNX output matches PyTorch to within 1.8e-07.
- INT8 dynamic quantization: model 8.5 MB → 2.1 MB (4× smaller), test AUC 0.7896 → 0.7896
  (measured on 200,000 test rows), p99 for 1,000 candidates 17.8 ms → 10.3 ms.

## Budget pacing (DeepFM's test predictions, 250,000 impressions)

Budget is 25% of what unconstrained bidding would spend, over 96 control steps.
**Clicks are real Criteo labels; market prices are simulated** (log-normal second-price
auction), so these are relative comparisons, not real-world dollar figures.

| strategy | ran out at | clicks | cost per click | pacing error |
|---|---|---|---|---|
| greedy (bid until broke) | 25% of day | 12,000 | 0.4106 | 37.3 pts |
| throttle (skip auctions) | end of day (on plan) | 11,706 | 0.4209 | 0.1 pts |
| **bid scaling (pCTR × multiplier)** | end of day (on plan) | **21,986** | **0.2241** | 1.8 pts |
| bid scaling, no model (average CTR) | end of day (on plan) | 15,234 | 0.3234 | 2.1 pts |

Bid scaling bought 88% more clicks than throttling for the same budget: throttling skips
auctions at random, while bid scaling skips the ones the model thinks are least likely to click.

### Same traffic, prices and budget; only the model changes

| model | clicks | cost per click | vs weakest model |
|---|---|---|---|
| LR | 21,272 | 0.2401 | +0.0% |
| FM | 21,268 | 0.2401 | +0.0% |
| DeepFM | 21,438 | 0.2382 | +0.8% |
| DCN-v2 | 21,414 | 0.2385 | +0.7% |
| no model (average CTR) | 14,774 | 0.3457 | −30.5% |

Having a model at all is worth 45% more clicks (DeepFM 21,438 vs 14,774). The gap between
models is small (0.8%) because their AUCs differ by only 0.006.

## Feature importance (DeepFM, permutation, 200,000 test rows)

Top fields by AUC drop when shuffled: I6 (−0.0150), C15 (−0.0101), I5 (−0.0086),
C23 (−0.0086), C14 (−0.0083).

## Data scaling (DeepFM, fixed 200,000-row test set)

| training rows | test log loss | test AUC | train time |
|---|---|---|---|
| 250,000 | 0.47584 | 0.7656 | 114s |
| 500,000 | 0.46993 | 0.7725 | 220s |
| 1,000,000 | 0.46565 | 0.7788 | 640s |
| 2,000,000 | 0.45689 | 0.7896 | 1319s |

No plateau is visible in this range: each doubling of training data cut log loss about 1.3%
and raised AUC by 0.006–0.011. With four points that haven't levelled off, a floor can't be
estimated, so I don't report one. (An earlier version of the fit reported a floor of 0.0075,
which is impossible for noisy click data; the code now refuses to report a floor in that case.)
