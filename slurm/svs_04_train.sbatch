#!/bin/bash
#SBATCH --job-name=svs-train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Train the set-value student and the pointwise ablation (one seed).
#   sbatch --export=ALL,SEED=0 slurm/svs_04_train.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SEED=${SEED:-0}
for MODE in set point; do
  run python scripts/svs_train_selector.py --mode $MODE --teacher data/svs/teacher --siglip data/svs/siglip \
      --questions data/svs/questions.jsonl --out runs/svs/${MODE}_seed$SEED --seed $SEED
done
