#!/bin/bash
#SBATCH --job-name=mvfp-vis
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Rerun the probes whose seen/unseen split depends on vis.npy (after scripts/rebuild_vis.py).
# Outputs get a _v2 suffix; the originals are kept. Overall mAP / MAE should reproduce.
#   sbatch --export=ALL,SEED=0 slurm/exp1_vis_rerun.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SEED=${SEED:-0}
EXTRA="model.d=768 model.enc_layers=2 model.mlp_ratio=2"
OUT=runs/exp1/d768/seed$SEED
for MODE in raw student raw+student; do
  CKPT=""; case "$MODE" in *student) CKPT="--ckpt $OUT/best.pt";; esac
  [ -f "$REPO/$OUT/probe_${MODE}_v2.json" ] || run python scripts/train_probe.py --config configs/exp1.yaml \
      --mode $MODE $CKPT --seed $SEED --out $OUT/probe_${MODE}_v2.json --set $EXTRA
done
for MODE in mean raw student; do
  CKPT=""; case "$MODE" in *student) CKPT="--ckpt $OUT/best.pt";; esac
  [ -f "$REPO/$OUT/count_${MODE}_v2.json" ] || run python scripts/train_count_probe.py --config configs/exp1.yaml \
      --mode $MODE $CKPT --seed $SEED --out $OUT/count_${MODE}_v2.json --set $EXTRA
done
