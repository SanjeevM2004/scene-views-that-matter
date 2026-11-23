#!/bin/bash
#SBATCH --job-name=mvfp-exp1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# One run of experiment 1: predictor training + probe rows. Resumable (last.pt, per-mode JSON).
#   sbatch --export=ALL,SEED=0 slurm/03_train_probe.sbatch
#   sbatch --export=ALL,SEED=0,NAME=d768,MODES="untrained student",EXTRA="model.d=768 model.enc_layers=2 model.mlp_ratio=2" slurm/03_train_probe.sbatch
# NAME: run variant (output runs/exp1/<NAME>/seed<SEED>); EXTRA: config overrides for every
# step; MODES: probe rows to run ("raw" does not depend on the model, so variants can skip it).
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
SEED=${SEED:-0}
NAME=${NAME:-}
EXTRA=${EXTRA:-}
MODES=${MODES:-raw untrained student}
OUT=runs/exp1/${NAME:+$NAME/}seed$SEED
echo "run: SEED=$SEED NAME=${NAME:-base} OUT=$OUT EXTRA='$EXTRA' MODES='$MODES'"
run python scripts/train_predictor.py --config configs/exp1.yaml --set seed=$SEED out_dir=$OUT $EXTRA
for MODE in $MODES; do
  CKPT=""; case "$MODE" in *student) CKPT="--ckpt $OUT/best.pt";; esac
  [ -f "$REPO/$OUT/probe_$MODE.json" ] || run python scripts/train_probe.py --config configs/exp1.yaml \
      --mode $MODE $CKPT --seed $SEED --out $OUT/probe_$MODE.json --set $EXTRA
done
