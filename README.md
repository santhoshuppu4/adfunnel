# adfunnel: CTR ranking → calibration and serving → budget pacing

**[Results page](https://santhoshuppu4.github.io/adfunnel/)** · built from real Criteo display-ad click logs on a laptop CPU

An end-to-end version of what an ads delivery system does for every impression, plus the analyses a team would run before shipping it:

| Stage | What it does | Output |
|---|---|---|
| **Rank** | Predicts the click-through rate (pCTR) with LR, FM, DeepFM and DCN-v2, trained on the same rows, with the split type stated in every table | AUC, log loss, normalized entropy |
| **Worth** | Runs every model through the same auction, with the same traffic, the same simulated market prices and the same budget | Clicks bought per model: model quality expressed as an advertiser outcome |
| **Calibrate** | Checks that predicted CTR matches actual CTR, which matters because bids are priced as `value x pCTR`, then fixes it with isotonic regression | Reliability diagram and calibration error, before and after |
| **Serve** | Exports to ONNX, verifies the outputs match PyTorch, builds an INT8 version, and times ranking 1, 100 and 1,000 candidates | p50/p99 latency, model size, AUC cost of INT8 |
| **Pace** | Replays a day of traffic through greedy spending, random throttling and bid-scaling pacing | Spend curve, when the budget runs out, clicks, cost per click |
| **Scale** | Trains on growing slices of data, holding the test rows fixed, and fits `log loss = c + a·N^-b` | How much more data would help, before paying for it |
| **Debug** | Permutation importance per field | Which features the model relies on |

One command (`scripts/run_all.sh`) runs everything. `scripts/report.py` writes the tables and `scripts/build_site.py` builds the results page, both straight from the files in `runs/`, so no number is typed by hand.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build, much smaller
pip install -r requirements-dev.txt
pytest -q                                                            # 24 tests on synthetic data
```

### Get the data (real Criteo click logs)

The data is the Criteo Display Advertising Challenge dataset: about 45M rows, 13 integer and 26 hashed categorical features, and a click label. It's licensed by Criteo for research use, so it isn't included here. Two options:

**A. RecZoo Criteo_x4 (recommended, no sign-up).** This is the public BARS-CTR benchmark version: a **random** 8:1:1 split into train, validation and test files, so results can be compared with published numbers on the same split.

```bash
pip install huggingface_hub
hf download reczoo/Criteo_x4 --repo-type dataset --local-dir data/criteo_x4      # 4 GB zip
# Take the first rows of each file straight from the zip (no 11 GB unzip):
unzip -p data/criteo_x4/Criteo_x4.zip train.csv | head -n 2000001 > data/train_2m.csv
unzip -p data/criteo_x4/Criteo_x4.zip valid.csv | head -n 250001  > data/valid_250k.csv
unzip -p data/criteo_x4/Criteo_x4.zip test.csv  | head -n 250001  > data/test_250k.csv
```

The rows are shuffled, so the first N rows are a random sample. (The extra line in each `head` keeps the header.)

**B. Kaggle `train.txt` (time-ordered).** Accept the rules at kaggle.com/c/criteo-display-ad-challenge and unpack `train.txt`. It's in time order, so a single file is split 80/10/10 by row order: train on the past, test on the future.

The loader detects both formats, and every report labels which split was used.

### Run everything

```bash
# Criteo_x4 benchmark files:
bash scripts/run_all.sh data/train_2m.csv 2000000 data/valid_250k.csv data/test_250k.csv
# or one time-ordered Kaggle file:
bash scripts/run_all.sh data/train.txt 2000000
# SKIP_SCALING=1 skips the scaling study (the slowest step)
```

Or step by step:

```bash
python -m adfunnel.train --data data/train.txt --max-rows 2000000 --model dcnv2   # also: lr, fm, deepfm
python -m adfunnel.calibrate --run runs/dcnv2
python -m adfunnel.serve_bench --run runs/dcnv2
python -m adfunnel.pacing --preds runs/dcnv2/test_preds.npz
python -m adfunnel.pacing --compare runs/lr runs/fm runs/deepfm runs/dcnv2 --out runs
python -m adfunnel.importance --run runs/dcnv2
python -m adfunnel.scaling --data data/train.txt --sizes 200000 400000 800000 1600000 --model deepfm
python scripts/report.py runs > runs/REPORT.md
python scripts/build_site.py runs docs              # then GitHub Settings > Pages > /docs
```

## Design decisions

- **Splits are labeled, never assumed.** With the time-ordered Kaggle file, the split is the first 80% for training, the next 10% for validation and the last 10% for testing, which is the honest setting because production models only ever see the past. With Criteo_x4, the benchmark's own random train/validation/test files are used as given, which makes the results comparable to BARS-CTR. Random splits tend to score a little higher than time splits, so every table states which one it is.
- **Vocabulary from training data only.** Tokens seen fewer than `--min-count` times in training share one out-of-vocabulary id per field. Values that first appear in val or test land there too, which is what happens in production.
- **Chunked loading into integer ids.** Rows become int ids as they're read, never held as Python strings, so millions of rows fit in a few GB of RAM.
- **Criteo integer transform.** `v > 2 → floor(log(v)²)` turns heavy-tailed counts into a few buckets that are embedded like categories.
- **Calibration next to AUC.** The evaluation reports normalized entropy (log loss relative to always predicting the base rate) and the ratio of mean predicted CTR to actual CTR, not only AUC.
- **Negative downsampling, corrected.** `--neg-keep 0.25` trains on 25% of non-clicks to cut training time. Predictions are mapped back with `q = p / (p + (1 - p) / w)` so they stay calibrated to real traffic, and a test covers the math.
- **Same-budget model comparison.** Every model sees identical market prices and the identical budget, and the budget is fixed from the first model's spend. Any difference in clicks comes from the model alone, which turns "AUC went up 0.01" into an advertiser outcome.
- **INT8 with an accuracy check.** Dynamic quantization stores weights and embedding tables in 8 bits. The benchmark re-scores real test rows with both models, so the size and latency savings are reported next to the AUC they cost.
- **Scaling study held fair.** Every size uses the same validation and test rows and the same vocabulary, and trains on the most recent N rows. The fitted exponent says how fast extra logs pay off.
- **Pacing controller.** Every slice of the day, the controller compares what it spent with what it should spend (remaining budget ÷ remaining slices) and multiplies its control by `(desired / actual)^0.5`. The square root damps oscillation. Bid scaling drops the lowest-value auctions first, which is why it buys more clicks than random throttling for the same budget.

## Limitations (read before quoting numbers)

- **The market side of the pacing simulator is synthetic.** Criteo logs have no auction data, so competing bids are drawn from a seeded log-normal distribution. The clicks are real labels. The simulator shows how strategies compare; it doesn't predict real ad revenue.
- **A single campaign.** The simulator models one campaign with one value per click. Real systems pace thousands of campaigns against each other.
- **Clicks only.** There's no conversion (CVR) stage yet.
- **Subsampled data.** Results use about 2M training rows, not the full 37M–45M, so they're below published full-data numbers. The scaling study estimates how much of that gap is data.

## Next

- Add CTR plus CVR multi-task learning (ESMM-style) on a dataset with conversions, such as Ali-CCP.
- Pace multiple campaigns against each other in one auction.
- Correct for delayed conversion feedback.
