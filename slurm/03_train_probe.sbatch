#!/bin/bash
#SBATCH --job-name=mvfp-exp1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# One seed of experiment 1: predictor training + all probe rows.
#   sbatch --export=ALL,SEED=0 slurm/03_train_probe.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
SEED=${SEED:-0}
OUT=runs/exp1/seed$SEED
run python scripts/train_predictor.py --config configs/exp1.yaml \
    --set seed=$SEED out_dir=$OUT
for MODE in raw untrained; do
  [ -f $REPO/$OUT/probe_$MODE.json ] || run python scripts/train_probe.py --config configs/exp1.yaml \
      --mode $MODE --seed $SEED --out $OUT/probe_$MODE.json
done
[ -f $REPO/$OUT/probe_student.json ] || run python scripts/train_probe.py --config configs/exp1.yaml \
    --mode student --ckpt $OUT/best.pt --seed $SEED --out $OUT/probe_student.json
