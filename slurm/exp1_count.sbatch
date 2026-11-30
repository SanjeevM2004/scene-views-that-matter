#!/bin/bash
#SBATCH --job-name=mvfp-count
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Counting probes on the existing exp1 d=768 runs (no predictor training). Resumable per mode.
#   sbatch --export=ALL,SEED=0 slurm/exp1_count.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SEED=${SEED:-0}
NAME=${NAME:-d768}
EXTRA=${EXTRA:-model.d=768 model.enc_layers=2 model.mlp_ratio=2}
MODES=${MODES:-mean raw raw2x2 untrained student raw+untrained raw+student}
OUT=runs/exp1/$NAME/seed$SEED
[ -f "$REPO/$OUT/best.pt" ] || { echo "missing $OUT/best.pt"; exit 1; }
for MODE in $MODES; do
  CKPT=""; case "$MODE" in *student) CKPT="--ckpt $OUT/best.pt";; esac
  [ -f "$REPO/$OUT/count_$MODE.json" ] || run python scripts/train_count_probe.py --config configs/exp1.yaml \
      --mode $MODE $CKPT --seed $SEED --out $OUT/count_$MODE.json --set $EXTRA
done
