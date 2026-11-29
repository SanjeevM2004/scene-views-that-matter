#!/bin/bash
# Exp1b step 2 (gap check), from the repo root; CPU node is enough for the pilot:
#   bash slurm/exp1b_step2.sh 2>&1 | tee /scratch/$USER/exp1b_step2.log
# tests -> seen/unseen labels at 5 cm + 3% -> DINOv2 cell features -> probes: prior, rays, raw.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
cd "$REPO"
W=${WORKERS:-16}
STEPS=${STEPS:-4000}

run python -m pytest tests/test_exp1b.py -q
run python scripts/exp1b_coverage.py --manifest data/exp1b/pilot.jsonl --root "$DATA/3dod" \
    --out data/exp1b/coverage.npz --workers "$W" --tol-abs 0.05 --tol-rel 0.03
[ -f data/exp1b/features/meta.json ] || run python scripts/exp1b_extract_patches.py \
    --manifest data/exp1b/pilot.jsonl --image-root "$DATA/3dod" --out data/exp1b/features
for MODE in prior rays raw; do
  run python scripts/exp1b_probe.py --mode "$MODE" --steps "$STEPS" --out "data/exp1b/probe_${MODE}.json"
done
