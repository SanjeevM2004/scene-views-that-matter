#!/bin/bash
#SBATCH --job-name=mvfp-query
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Query probes (object location, new-view visibility) on the exp1 d=768 runs. Resumable per file.
#   sbatch --export=ALL,SEED=0 slurm/exp1_query.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SEED=${SEED:-0}
EXTRA="model.d=768 model.enc_layers=2 model.mlp_ratio=2"
OUT=runs/exp1/d768/seed$SEED
TASKS=${TASKS:-loc vis}
MODES=${MODES:-raw raw+pose pose untrained student}
for TASK in $TASKS; do
  for MODE in $MODES; do
    CKPT=""; [ "$MODE" = student ] && CKPT="--ckpt $OUT/best.pt"
    [ -f "$REPO/$OUT/query_${TASK}_${MODE}.json" ] || run python scripts/train_query_probe.py --config configs/exp1.yaml \
        --task $TASK --mode $MODE $CKPT --seed $SEED --out $OUT/query_${TASK}_${MODE}.json --set $EXTRA
  done
done
