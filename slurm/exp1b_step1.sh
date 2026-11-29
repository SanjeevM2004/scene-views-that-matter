#!/bin/bash
# Exp1b step 1 on a CPU node (no GPU hours), from the repo root:
#   bash slurm/exp1b_step1.sh 2>&1 | tee /scratch/$USER/exp1b_step1.log
# tests -> fetch pilot depth -> depth/pose check -> seen/unseen coverage table.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
cd "$REPO"
N_TRAIN=${N_TRAIN:-200}
N_VAL=${N_VAL:-100}
W=${WORKERS:-16}

run python -m pytest tests/test_exp1b.py -q
run python scripts/exp1b_fetch_depth.py --manifest data/arkit_manifest.jsonl --root "$DATA/3dod" \
    --n-train "$N_TRAIN" --n-val "$N_VAL" --list-out data/exp1b/pilot.jsonl --workers "$W" --with-mesh
run python scripts/exp1b_depth_check.py --manifest data/exp1b/pilot.jsonl --root "$DATA/3dod" \
    --n-scans 30 --out-dir data/exp1b/check
run python scripts/exp1b_coverage.py --manifest data/exp1b/pilot.jsonl --root "$DATA/3dod" \
    --out data/exp1b/coverage.npz --workers "$W"
