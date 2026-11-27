#!/bin/bash
#SBATCH --job-name=svs-siglip
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# SigLIP image features for all 32 views of every scan + text features for every question.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
run python scripts/svs_extract_siglip.py --pack-dir "$BASE/arkit_packed" \
    --questions data/svs/questions.jsonl data/svs/vsi_arkit.jsonl --out data/svs/siglip
