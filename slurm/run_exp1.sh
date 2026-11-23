#!/bin/bash
# Experiment 1 driver (run on a CPU node, from the repo root, in the background):
#   nohup bash slurm/run_exp1.sh > /scratch/$USER/run_exp1.log 2>&1 &
# 1. waits for slurm/download_parallel.sh to finish
# 2. prep + image packing on this CPU node (view selection, labels, visibility, decode/resize)
# 3. submits GPU jobs: feature extraction -> train + probes for SEEDS (default: seed 0 only,
#    so the first real result can be checked before spending GPU hours on more seeds)
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
cd "$REPO"
SEEDS=${SEEDS:-0}

while pgrep -f download_parallel.sh > /dev/null; do sleep 60; done
echo "[$(date +%T)] download finished: $(ls "$DATA/3dod/Training" | wc -l) Training, $(ls "$DATA/3dod/Validation" 2>/dev/null | wc -l) Validation scans"

run python scripts/prep_arkitscenes.py --root "$DATA/3dod" --metadata "$DATA/3dod/metadata.csv" \
    --out data/arkit_manifest.jsonl --workers 20
echo "[$(date +%T)] prep done: $(wc -l < data/arkit_manifest.jsonl) scans in manifest"

run python scripts/extract_features.py --manifest data/arkit_manifest.jsonl --image-root "$DATA/3dod" \
    --pack-dir "$BASE/arkit_packed" --out data/arkit_features --pack-only --workers 20
echo "[$(date +%T)] images packed: $(ls "$BASE/arkit_packed" | wc -l) scans, $(du -sh "$BASE/arkit_packed" | cut -f1)"

J1=$(sbatch --parsable slurm/02_extract.sbatch)
echo "[$(date +%T)] submitted feature extraction: job $J1"
for S in $SEEDS; do
  J=$(sbatch --parsable --dependency=afterok:"$J1" --export=ALL,SEED="$S" slurm/03_train_probe.sbatch)
  echo "[$(date +%T)] submitted train+probes seed $S: job $J (starts after $J1)"
done
