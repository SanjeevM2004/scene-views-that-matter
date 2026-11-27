#!/bin/bash
#SBATCH --job-name=svs-teacher
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Teacher labels on random view subsets. Run as an array, one shard per task, e.g. 12k train/val
# questions in 4 shards (~1 h each, estimate):
#   sbatch --array=0-3 --export=ALL,N_SHARDS=4 slurm/svs_03_teacher.sbatch
# Test-split labels (only for the teacher_dm upper bound in eval):
#   sbatch --array=0 --export=ALL,N_SHARDS=1,SPLITS=test,LIMIT=1500,OUT=data/svs/teacher_test slurm/svs_03_teacher.sbatch
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SHARD=${SLURM_ARRAY_TASK_ID:-0}
N_SHARDS=${N_SHARDS:-1}
SPLITS=${SPLITS:-train val}
LIMIT=${LIMIT:-12000}
OUT=${OUT:-data/svs/teacher}
UPSCALE=${UPSCALE:-1}
run python scripts/svs_teacher_label.py --questions data/svs/questions.jsonl --splits $SPLITS \
    --pack-dir "$BASE/arkit_packed" --out $OUT --limit $LIMIT --shard $SHARD --n-shards $N_SHARDS \
    --upscale $UPSCALE --batch-size 8
