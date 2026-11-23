#!/bin/bash
# Download ARKitScenes 3DOD (per-scan zip: frames, poses, intrinsics, boxes) with Apple's script.
# Run from the repo root (CPU work; no GPU needed):
#   N=50 bash slurm/00_download.sh      # pilot: 40 Training + 10 Validation scans
#   N=0  bash slurm/00_download.sh      # everything in the 3DOD train/val split
# Layout produced: $DATA/3dod/{Training,Validation}/<video_id>/..., $DATA/3dod/metadata.csv
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"   # repo lives on scratch
N=${N:-50}
mkdir -p "$DATA"
[ -d "$DATA/ARKitScenes" ] || git clone -q --depth 1 https://github.com/apple/ARKitScenes.git "$DATA/ARKitScenes"
SPLITS=$DATA/ARKitScenes/threedod/3dod_train_val_splits.csv
if [ "$N" -gt 0 ]; then
  # awk, not grep|head: with pipefail, head closing the pipe early kills the script
  awk -F, -v nt=$((N - N / 5)) -v nv=$((N / 5)) '{sub(/\r$/,"")} NR==1 || ($3=="Training" && t++<nt) || ($3=="Validation" && v++<nv)' "$SPLITS" > "$DATA/pilot_ids.csv"
  SPLITS=$DATA/pilot_ids.csv
fi
echo "downloading $(($(wc -l < "$SPLITS") - 1)) scans listed in $SPLITS"
run python "$DATA/ARKitScenes/download_data.py" 3dod --video_id_csv "$SPLITS" --download_dir "$DATA"
echo "size on disk: $(du -sh "$DATA/3dod" | cut -f1)  scans with poses: $(find "$DATA/3dod" -name lowres_wide.traj | wc -l)"
