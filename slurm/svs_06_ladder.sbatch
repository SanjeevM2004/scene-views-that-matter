#!/bin/bash
#SBATCH --job-name=svs-ladder
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=slurm-%x-%A_%a.out
# K ladder per selector on VSI-Bench ARKitScenes for the minimum-views analysis (MIN_VIEWS.md).
# One array task per selector; task 0 is all 32 views (the reference). Resumable per (method, K):
# a requeued or resubmitted task skips finished files.
#   sbatch slurm/svs_06_ladder.sbatch
#   sbatch --array=1 slurm/svs_06_ladder.sbatch                 (one selector only)
#   sbatch --export=ALL,KS="1 2 3 4 6 8 12 16" slurm/svs_06_ladder.sbatch   (finer ladder)
# Then on a CPU node: see the svs_min_views.py command in MIN_VIEWS.md.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
METHODS=(all siglip_mmr siglip_topk uniform_time fps random)
METHOD=${METHODS[${SLURM_ARRAY_TASK_ID:-0}]}
KS=${KS:-1 2 4 8 16}
OUT=${OUT:-runs/svs/ladder}
UPSCALE=${UPSCALE:-1}
run python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl --pack-dir $BASE/arkit_packed \
    --siglip data/svs/siglip --upscale $UPSCALE --methods $METHOD --ks $KS --out $OUT/$METHOD
