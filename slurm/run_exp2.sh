#!/bin/bash
# Experiment 2 driver, part 1 (run on a CPU node from the repo root; needs exp1's
# data/arkit_manifest.jsonl and $BASE/arkit_packed):
#   bash slurm/run_exp2.sh 2>&1 | tee /scratch/$USER/run_exp2.log
# 1. installs the extra packages (Qwen2.5-VL needs transformers >= 4.49)
# 2. templated questions + per-view object visibility (CPU)
# 3. VSI-Bench ARKitScenes subset mapped onto manifest scans (CPU, internet)
# 4. submits the step-0 headroom job and SigLIP extraction (GPU)
# Teacher labels / training / eval are submitted by hand after step 0 is checked (EXP2.md).
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
cd "$REPO"
run pip install -q "transformers>=4.49" "datasets>=2.18" torchvision accelerate sentencepiece protobuf
run "python -c 'import transformers; print(transformers.__version__)'"
[ -f data/arkit_manifest.jsonl ] || { echo "missing data/arkit_manifest.jsonl (run exp1 prep first)"; exit 1; }

run python scripts/svs_make_questions.py --manifest data/arkit_manifest.jsonl --root "$DATA/3dod" \
    --out data/svs --workers 20
run python scripts/svs_vsi.py --manifest data/arkit_manifest.jsonl --out data/svs/vsi_arkit.jsonl

J0=$(sbatch --parsable slurm/svs_01_step0.sbatch)
J1=$(sbatch --parsable slurm/svs_02_siglip.sbatch)
echo "[$(date +%T)] submitted step 0 (job $J0) and SigLIP extraction (job $J1)"
