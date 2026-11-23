#!/bin/bash
# One-shot setup + checks on an HPC GPU node. Run from the repo root:
#   bash slurm/setup_and_check.sh 2>&1 | tee $HOME/mvfp_check.log
# Safe to re-run: every stage skips work that is already done.
# Stages: node/tools/internet -> venv -> unit tests -> GPU synthetic smoke ->
#         DINOv2 throughput -> 50-scan ARKitScenes pilot -> --inspect -> pilot
#         prep + features -> projected full-dataset disk/time.
# Does NOT start the real experiment.
set -uo pipefail
source slurm/env.sh
mkdir -p "$BASE" "$HF_HOME" "$PIP_CACHE_DIR"
hr() { echo; echo "================ $* ================"; }
ok() { echo "[OK] $*"; }
bad() { echo "[PROBLEM] $*"; }

hr "1. node"
hostname; nproc; free -g | head -2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || bad "no GPU visible"
df -h "$BASE" | tail -1
for t in python3 git curl unzip singularity sbatch; do printf "%-12s %s\n" "$t" "$(command -v $t || echo MISSING)"; done
python3 --version

hr "2. internet"
for u in https://github.com https://pypi.org https://download.pytorch.org https://huggingface.co \
         https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod/metadata.csv; do
  code=$(curl -s -o /dev/null -m 15 -w "%{http_code}" -I "$u"); printf "%-90s %s\n" "$u" "$code"
done

hr "3. python env ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV" || { bad "venv creation failed"; exit 1; }
fi
source "$VENV/bin/activate"
pip install -q --upgrade pip
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q -r requirements.txt pandas
python - <<'EOF'
import torch, transformers, sklearn, numpy
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__, "| numpy", numpy.__version__)
EOF

hr "4. unit tests"
python -m pytest tests -q 2>&1 | tail -3

hr "5. GPU smoke (synthetic, 2000 steps, full model)"
[ -f data/synthetic/meta.json ] || python scripts/make_synthetic.py --out data/synthetic --n-scans 2000
rm -rf runs/gpu_smoke
python scripts/train_predictor.py --config configs/exp1.yaml --set features_dir=data/synthetic \
  out_dir=runs/gpu_smoke train.steps=2000 train.warmup=100 train.eval_every=1000 2>&1 | grep -E "params|VAL|done|peak|Error"
python scripts/train_probe.py --config configs/exp1.yaml --mode student --ckpt runs/gpu_smoke/best.pt \
  --out runs/gpu_smoke/probe.json --set features_dir=data/synthetic probe.epochs=5 probe.ks=[4] 2>&1 | grep -E "K=|Error"

hr "6. DINOv2-B throughput (random images, 224x168)"
python - <<'EOF'
import time, torch
from transformers import AutoModel
m = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
x = torch.randn(32, 3, 224, 168, device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for _ in range(3): m(pixel_values=x)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): m(pixel_values=x)
    torch.cuda.synchronize()
print(f"{20*32/(time.time()-t):.0f} images/s; one scan (32 views) = {(time.time()-t)/20*1000:.0f} ms")
EOF

hr "7. ARKitScenes pilot download (50 scans)"
if [ ! -f "$DATA/.pilot_done" ]; then
  t0=$(date +%s)
  N=50 bash slurm/00_download.sh && touch "$DATA/.pilot_done"
  echo "download took $(( $(date +%s) - t0 ))s"
fi
NSCAN=$(find "$DATA/3dod" -name lowres_wide.traj 2>/dev/null | wc -l)
SIZE_KB=$(du -sk "$DATA/3dod" 2>/dev/null | cut -f1)
echo "pilot scans on disk: $NSCAN, size $((SIZE_KB/1024)) MB"
[ "$NSCAN" -gt 0 ] || { bad "no scans downloaded - stopping here"; exit 1; }
FULL=$(( $(wc -l < "$DATA/ARKitScenes/threedod/3dod_train_val_splits.csv") - 1 ))
echo "projected full 3DOD: $FULL scans x $((SIZE_KB/NSCAN/1024)) MB = $((SIZE_KB/NSCAN*FULL/1024/1024)) GB (scratch free: $(df -h "$BASE" | tail -1 | awk '{print $4}'))"

hr "8. conventions (--inspect on 10 scans)"
python scripts/prep_arkitscenes.py --root "$DATA/3dod" --metadata "$DATA/3dod/metadata.csv" --inspect 10 2>&1 | tail -80

hr "9. pilot prep + feature extraction"
python scripts/prep_arkitscenes.py --root "$DATA/3dod" --metadata "$DATA/3dod/metadata.csv" \
  --out data/pilot_manifest.jsonl --workers 8 2>&1 | tail -8
t0=$(date +%s)
python scripts/extract_features.py --manifest data/pilot_manifest.jsonl --image-root "$DATA/3dod" \
  --out data/pilot_features --workers 8 2>&1 | grep -vE "^[0-9]+/" | tail -6
echo "feature extraction took $(( $(date +%s) - t0 ))s for the pilot"
python - <<'EOF'
import json, numpy as np
p = np.load("data/pilot_features/presence.npy"); v = np.load("data/pilot_features/vis.npy")
m = json.loads(open("data/pilot_features/meta.json").read())
print("scans", p.shape[0], "| folds", {f: m["folds"].count(f) for f in set(m["folds"])})
print("objects per scan (mean classes present):", p.sum(1).mean().round(2))
print("class frequency:", dict(zip(m["classes"], p.sum(0).astype(int).tolist())))
print("fraction of present classes visible in a random 4-view subset:",
      np.mean([(v[i, np.random.permutation(v.shape[1])[:4]].any(0) & (p[i] > 0)).sum() / max(1, p[i].sum())
               for i in range(len(p))]).round(3))
EOF

hr "done - paste everything above back to Claude"
