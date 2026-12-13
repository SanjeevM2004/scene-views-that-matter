#!/usr/bin/env bash
# After dinov2_depth_distill finishes training: evaluate it, add the object-recognition probe to the other models,
# run CUT3R, regenerate figures. Resumable (DONE markers, per-room caches); one GPU job at a time.
#   bash eval/run_after_distill.sh
set -u
cd "$(dirname "$0")/.."
KS=$(python -c "print(','.join(map(str,list(range(1,31))+list(range(35,101,5)))))")
LOG=results/performance/after_distill.log
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
stage() {  # stage <name> <marker> <command...>
  local name=$1 marker=$2; shift 2
  if [ -f "$marker" ]; then log "skip $name (done)"; return 0; fi
  for attempt in 1 2 3; do
    log "start $name (attempt $attempt)"
    if "$@"; then touch "$marker"; log "done $name"; return 0; fi
    log "FAILED $name (attempt $attempt)"; sleep 30
  done
  log "GAVE UP $name"; return 1
}
rescore() {  # rescore <model>: keep its R/S/B probes, fit the object probe, recompute all rows
  local m=$1
  if [ ! -f results/performance/$m/rescored_rec ]; then rm -rf results/performance/$m/rooms; touch results/performance/$m/rescored_rec; fi
  python eval/evaluate.py --model "$m" --ks "$KS" --resume --reuse_probe
}

until [ -f checkpoints/dinov2_depth_distill/model.pt ]; do sleep 60; done
log "dinov2_depth_distill trained"
mkdir -p results/performance/dinov2_depth_distill
stage distill_eval results/performance/dinov2_depth_distill/DONE \
  python eval/evaluate.py --model dinov2_depth_distill --ks "$KS" --resume --reuse_probe
python eval/ladder_plot.py >> "$LOG" 2>&1 && log "figures (with distill)"
stage dinov2_rec results/performance/dinov2/DONE_rec rescore dinov2
stage geostream_rec results/performance/dinov2_geostream/DONE_rec rescore dinov2_geostream
python eval/ladder_plot.py >> "$LOG" 2>&1 && log "figures (with rec)"
stage cut3r results/performance/sota_cut3r/DONE python eval/sota_cut3r.py
stage vggtmini_rec results/performance/dinov2_vggtmini/DONE_rec rescore dinov2_vggtmini
python eval/ladder_plot.py >> "$LOG" 2>&1 && log "final figures saved"
log "AFTER-DISTILL DONE"
