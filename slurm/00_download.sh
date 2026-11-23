#!/bin/bash
# Download ARKitScenes 3DOD (frames, poses, intrinsics, boxes) with Apple's script.
# Run on a CPU node (or interactively) - no GPU needed.
#   N=50 bash slurm/00_download.sh      # pilot: first 50 scans, to measure size per scan
#   N=0  bash slurm/00_download.sh      # everything in the 3DOD train/val split
#
# UNVERIFIED: script name, subcommand and CSV path are taken from the
# apple/ARKitScenes README; check `python download_data.py -h` on first use.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
N=${N:-50}
mkdir -p "$DATA"
cd "$DATA"
[ -d ARKitScenes ] || git clone --depth 1 https://github.com/apple/ARKitScenes.git
SPLITS=$DATA/ARKitScenes/threedod/3dod_train_val_splits.csv
cp ARKitScenes/raw/metadata.csv "$DATA/metadata.csv" 2>/dev/null || echo "metadata.csv not found - visit_id/sky_direction unavailable"
if [ "$N" -gt 0 ]; then
  # keep header + a mix of both folds
  { head -1 "$SPLITS"; grep -i training "$SPLITS" | head -$((N * 4 / 5)); grep -i validation "$SPLITS" | head -$((N / 5)); } > pilot_ids.csv
  SPLITS=$DATA/pilot_ids.csv
fi
run python "$DATA/ARKitScenes/download_data.py" 3dod \
    --video_id_csv "$SPLITS" --download_dir "$DATA"
du -sh "$DATA/3dod" && find "$DATA/3dod" -name lowres_wide.traj | wc -l
