#!/bin/bash
#SBATCH --job-name=svs-step0
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Step 0 headroom check: Qwen2.5-VL-7B on VSI-Bench ARKitScenes questions with uniform / FPS /
# random views at K = 1..16, plus all 32. Resumable (one jsonl per method x K).
#   sbatch slurm/svs_01_step0.sbatch                      # 224x168 views (48 tokens each)
#   sbatch --export=ALL,UPSCALE=2 slurm/svs_01_step0.sbatch   # 448x336 (192 tokens each)
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
UPSCALE=${UPSCALE:-1}
run python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl --pack-dir "$BASE/arkit_packed" \
    --methods all uniform_time fps random --ks 1 2 4 8 16 --upscale $UPSCALE --out runs/svs/step0_up$UPSCALE
