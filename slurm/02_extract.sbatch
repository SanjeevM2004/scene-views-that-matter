#!/bin/bash
#SBATCH --job-name=mvfp-extract
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# DINOv2-B CLS + 2x2 patch grid for ~5k scans x 32 views (~2.3k img/s on the A100).
# Reads images pre-decoded on a CPU node (extract_features.py --pack-only, see run_exp1.sh),
# so the GPU is not left waiting on ~160k PNG reads (20-minute idle-shutdown rule).
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
run python scripts/extract_features.py --manifest data/arkit_manifest.jsonl \
    --image-root "$DATA/3dod" --pack-dir "$BASE/arkit_packed" --out data/arkit_features --workers 12
run python scripts/inspect_features.py data/arkit_features
