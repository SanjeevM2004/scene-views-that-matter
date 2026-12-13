#!/usr/bin/env bash
# Overnight orchestration of the ladder experiments (200 training rooms, 20 test rooms).
# Every stage is resumable and leaves a DONE marker, so re-running this script continues where it stopped.
# One GPU job at a time (VRAM headroom), each stage retried up to 3 times.
#   bash eval/run_ladder_experiments.sh
set -u
cd "$(dirname "$0")/.."
KS=$(python -c "print(','.join(map(str,list(range(1,31))+list(range(35,101,5)))))")
LOG=results/performance/ladder_run.log
mkdir -p results/performance
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

stage() {  # stage <name> <done-marker> <command...>
  local name=$1 marker=$2; shift 2
  if [ -f "$marker" ]; then log "skip $name (done)"; return 0; fi
  for attempt in 1 2 3; do
    log "start $name (attempt $attempt)"
    if "$@"; then touch "$marker"; log "done $name"; return 0; fi
    log "FAILED $name (attempt $attempt), retrying in 30 s"; sleep 30
  done
  log "GAVE UP $name"; return 1
}

wait_free_gpu() {  # wait until no other python process holds > 1 GB of VRAM
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 60; done
}

# 1) DINOv2 frozen baseline (probes on 200 rooms) -- usually started separately; resumes if needed
wait_free_gpu
stage dinov2_eval results/performance/dinov2/DONE \
  python eval/evaluate.py --model dinov2 --ks "$KS" --resume --reuse_probe

# 2) ours, trained on 200 rooms (a finished model.pt counts as done)
[ -f checkpoints/dinov2_geostream/model.pt ] && touch checkpoints/dinov2_geostream/DONE
stage ours_train checkpoints/dinov2_geostream/DONE \
  python eval/train_geo.py --model dinov2_geostream --steps 3000 --batch 12 --resume
mkdir -p results/performance/dinov2_geostream_80rooms
[ -f results/performance/dinov2_geostream/metrics.csv ] && [ ! -f results/performance/dinov2_geostream_80rooms/metrics.csv ] \
  && mv results/performance/dinov2_geostream/* results/performance/dinov2_geostream_80rooms/ 2>/dev/null
wait_free_gpu
stage ours_eval results/performance/dinov2_geostream/DONE \
  python eval/evaluate.py --model dinov2_geostream --ks "$KS" --resume --reuse_probe

# 3) VGGT-style architecture, trained on the same 200 rooms with the same losses
mkdir -p checkpoints/dinov2_vggtmini
[ -f checkpoints/dinov2_vggtmini/model.pt ] && touch checkpoints/dinov2_vggtmini/DONE
wait_free_gpu
if stage vggtmini_train checkpoints/dinov2_vggtmini/DONE \
     python eval/train_geo.py --model dinov2_vggtmini --steps 3000 --batch 12 --resume; then
  stage vggtmini_eval results/performance/dinov2_vggtmini/DONE \
    python eval/evaluate.py --model dinov2_vggtmini --ks "$KS" --resume --reuse_probe
else
  log "vggtmini training failed: its evaluation is skipped (never score an untrained model)"
fi

# 4) VGGT zero-shot summary (predictions already cached) and the figures
stage vggt_summary results/performance/sota_vggt_w518/DONE python eval/sota_vggt.py --width 518
python eval/ladder_plot.py >> "$LOG" 2>&1 && log "figures saved"
python eval/kstar.py --trained dinov2_geostream >> "$LOG" 2>&1
log "ALL DONE"
