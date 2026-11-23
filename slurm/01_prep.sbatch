#!/bin/bash
#SBATCH --job-name=mvfp-prep
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
# CPU only: view selection, labels, visibility. No GPU hours used.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
run python scripts/prep_arkitscenes.py --root "$DATA/3dod" \
    --metadata "$DATA/3dod/metadata.csv" --out data/arkit_manifest.jsonl --workers 32 \
    --camera-convention "${CONVENTION:-opencv}" --up-axis "${UP_AXIS:-auto}"
