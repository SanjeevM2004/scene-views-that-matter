#!/bin/bash
#SBATCH --job-name=svs-eval
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# All methods x K on VSI-Bench ARKitScenes (QSET=vsi) or templated test questions (QSET=test).
#   sbatch --export=ALL,QSET=vsi,SEED=0 slurm/svs_05_eval.sbatch
#   sbatch --export=ALL,QSET=test,SEED=0 slurm/svs_05_eval.sbatch   (adds coverage_gt, teacher_dm)
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
SEED=${SEED:-0}
QSET=${QSET:-vsi}
UPSCALE=${UPSCALE:-1}
COMMON="--pack-dir $BASE/arkit_packed --siglip data/svs/siglip --upscale $UPSCALE --ks 2 4 8
        --student-set runs/svs/set_seed$SEED/best.pt --student-point runs/svs/point_seed$SEED/best.pt"
METHODS="all uniform_time fps random siglip_topk siglip_mmr student_point student_set student_set_adapt"
if [ "$QSET" = vsi ]; then
  run python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl $COMMON --methods $METHODS coverage_gt \
      --out runs/svs/eval_vsi_seed$SEED
else
  TD=""; [ -d data/svs/teacher_test ] && TD="--teacher data/svs/teacher_test" && METHODS="$METHODS teacher_dm"
  run python scripts/svs_eval.py --questions data/svs/questions.jsonl --splits test --limit 1500 $COMMON $TD \
      --methods $METHODS coverage_gt --out runs/svs/eval_test_seed$SEED
fi
