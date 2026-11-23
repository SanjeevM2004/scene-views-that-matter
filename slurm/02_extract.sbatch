#!/bin/bash
#SBATCH --job-name=mvfp-extract
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# DINOv2-B on ~5k scans x 32 views (~2.3k img/s on the A100; reading PNGs is the bottleneck). Keep image decoding fast
# (12 workers) so the GPU never idles 20 min (auto-shutdown rule).
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
run python scripts/extract_features.py --manifest data/arkit_manifest.jsonl \
    --image-root "$DATA/3dod" --out data/arkit_features --workers 12
