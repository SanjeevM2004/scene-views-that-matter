#!/usr/bin/env bash
# After eval/run_ladder_experiments.sh: rescore DINOv2 with the final ladder protocol, then all figures.
set -u
cd "$(dirname "$0")/.."
LOG=results/performance/ladder_run.log
KS=$(python -c "print(','.join(map(str,list(range(1,31))+list(range(35,101,5)))))")
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
until grep -q "ALL DONE" "$LOG" 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 60; done
for attempt in 1 2 3; do
  log "start dinov2_rescore (attempt $attempt)"
  python eval/evaluate.py --model dinov2 --ks "$KS" --resume --reuse_probe && { log "done dinov2_rescore"; break; }
  log "FAILED dinov2_rescore"; sleep 30
done
python eval/sota_vggt.py --width 518 > /dev/null 2>&1 && log "done vggt_summary (final protocol)"
python eval/ladder_plot.py >> "$LOG" 2>&1 && log "final figures saved"
python eval/kstar.py --trained dinov2_geostream >> "$LOG" 2>&1
log "FINALIZE DONE"
