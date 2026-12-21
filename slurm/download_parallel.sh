#!/bin/bash
# Parallel ARKitScenes 3DOD download that keeps only what experiment 1 needs.
# Sequential download_data.py managed ~2.3 scans/min (unzip onto NFS scratch is the
# bottleneck), i.e. ~36 h for all 5k scans. Here: P workers, zip fetched to node-local
# /tmp, and only lowres_wide frames, poses, intrinsics and annotations are unzipped
# (no depth, no mesh), which roughly halves the bytes written to scratch.
#
#   N=0  P=16 bash slurm/download_parallel.sh     # all scans in the 3DOD train/val split
#   N=200 P=16 bash slurm/download_parallel.sh    # first 200 (Training and Validation mixed)
#   FOLDS=Validation DEPTH=1 bash slurm/download_parallel.sh   # only the ~550 Validation scans
#       (all VSI-Bench test rooms), plus lowres_depth for the depth-coverage rule (MIN_VIEWS.md)
# Resumable: scans whose lowres_wide.traj already exists are skipped.
set -euo pipefail
source "${REPO:-/scratch/$USER/scene-views-that-matter}/slurm/env.sh"
N=${N:-0}
P=${P:-16}
FOLDS=${FOLDS:-Training Validation}
DEPTH=${DEPTH:-0}
URL=https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod
mkdir -p "$DATA/3dod"
[ -d "$DATA/ARKitScenes" ] || git clone -q --depth 1 https://github.com/apple/ARKitScenes.git "$DATA/ARKitScenes"
[ -f "$DATA/3dod/metadata.csv" ] || curl -sf "$URL/metadata.csv" -o "$DATA/3dod/metadata.csv"
LIST=$(mktemp)
awk -F, -v folds="$FOLDS" 'BEGIN {n = split(folds, f, " "); for (i = 1; i <= n; i++) keep[f[i]] = 1}
  NR>1 {sub(/\r$/,""); if ($3 in keep) print $1" "$3}' "$DATA/ARKitScenes/threedod/3dod_train_val_splits.csv" > "$LIST"
if [ "$N" -gt 0 ]; then
  shuf -n "$N" --random-source=<(yes) "$LIST" > "$LIST.n"   # fixed seed; no pipe (pipefail)
  mv "$LIST.n" "$LIST"
fi
echo "$(wc -l < "$LIST") scans requested, $P workers, writing to $DATA/3dod"

fetch() {
  id=$1; fold=$2; dst=$DATA/3dod/$fold
  extra=""; [ "$DEPTH" = 1 ] && extra="$id/${id}_frames/lowres_depth/*"
  if [ -f "$dst/$id/${id}_frames/lowres_wide.traj" ]; then
    [ "$DEPTH" = 1 ] && [ ! -d "$dst/$id/${id}_frames/lowres_depth" ] || return 0
  fi
  tmp=$(mktemp -d /tmp/ark.XXXXXX)
  if curl -sf --retry 3 "$URL/$fold/$id.zip" -o "$tmp/$id.zip"; then
    mkdir -p "$dst"
    unzip -qo "$tmp/$id.zip" "$id/${id}_frames/lowres_wide/*" "$id/${id}_frames/lowres_wide_intrinsics/*" \
      "$id/${id}_frames/lowres_wide.traj" "$id/${id}_3dod_annotation.json" $extra -d "$dst" 2>/dev/null \
      || echo "unzip problem: $id"
  else
    echo "download failed: $fold/$id"
  fi
  rm -rf "$tmp"
}
export -f fetch; export DATA URL DEPTH
t0=$(date +%s)
xargs -P "$P" -n 2 bash -c 'fetch "$0" "$1"' < "$LIST"
rm -f "$LIST"
# Summary via directory listing only: find/du over ~3M files on NFS took >1.5 h and
# held up run_exp1.sh, which waits for this script to exit.
echo "done in $(( $(date +%s) - t0 ))s; scan dirs: $(ls "$DATA/3dod/Training" 2>/dev/null | wc -l) Training, $(ls "$DATA/3dod/Validation" 2>/dev/null | wc -l) Validation"
