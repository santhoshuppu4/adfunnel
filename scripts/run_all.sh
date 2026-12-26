#!/usr/bin/env bash
# Full pipeline: four models -> calibration -> serving (FP32 + INT8) -> pacing ->
# same-budget model comparison -> feature importance -> data scaling study ->
# results tables and the results page.
#
# One time-ordered file (Kaggle train.txt), split 80/10/10 by row order:
#   bash scripts/run_all.sh data/train.txt 2000000
# A benchmark's own train/validation/test files (e.g. RecZoo Criteo_x4):
#   bash scripts/run_all.sh data/train_2m.csv 2000000 data/valid_250k.csv data/test_250k.csv
#
# SKIP_SCALING=1 skips the scaling study (the slowest step).
set -euo pipefail
DATA=${1:?usage: run_all.sh <train file> [max_rows] [val file test file]}
ROWS=${2:-2000000}
VAL=${3:-}
TEST=${4:-}
SPLIT_ARGS=()
if [ -n "$VAL" ] || [ -n "$TEST" ]; then
  [ -n "$VAL" ] && [ -n "$TEST" ] || { echo "give both a validation and a test file"; exit 1; }
  SPLIT_ARGS=(--val-data "$VAL" --test-data "$TEST")
fi

for MODEL in lr fm deepfm dcnv2; do
  echo "=== train $MODEL ==="
  python3 -m adfunnel.train --data "$DATA" --max-rows "$ROWS" --model "$MODEL" "${SPLIT_ARGS[@]}"
done

BEST=$(python3 - <<'PY'
import json, pathlib
runs = {p.name: json.loads((p / "metrics.json").read_text())["test"]["auc"]
        for p in pathlib.Path("runs").iterdir() if (p / "metrics.json").exists()}
print(max(runs, key=runs.get))
PY
)
echo "=== best model by test AUC: $BEST ==="

python3 -m adfunnel.calibrate --run runs/lr runs/fm runs/deepfm runs/dcnv2
python3 -m adfunnel.serve_bench --run "runs/$BEST"
python3 -m adfunnel.pacing --preds "runs/$BEST/test_preds.npz"
python3 -m adfunnel.pacing --compare runs/lr runs/fm runs/deepfm runs/dcnv2 --out runs
python3 -m adfunnel.importance --run "runs/$BEST"

if [ "${SKIP_SCALING:-0}" != "1" ]; then
  if [ ${#SPLIT_ARGS[@]} -gt 0 ]; then
    MAXN=$ROWS            # validation and test come from their own files
  else
    MAXN=$(( ROWS - 400000 ))  # largest size + 200k validation + 200k test must fit
  fi
  python3 -m adfunnel.scaling --data "$DATA" --model deepfm "${SPLIT_ARGS[@]}" \
    --sizes $(( MAXN / 8 )) $(( MAXN / 4 )) $(( MAXN / 2 )) "$MAXN"
fi

python3 scripts/report.py runs | tee runs/REPORT.md
python3 scripts/build_site.py runs docs
echo "Done. Open docs/index.html, and paste runs/REPORT.md into BENCHMARKS.md."
