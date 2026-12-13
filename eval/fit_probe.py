#!/usr/bin/env python3
"""Fit ONLY the occupancy probe R of a trained model (same recipe as eval/evaluate.py: fit rooms + validation rooms
from the TRAIN split of results/performance/dinov2_depth_fuse/split.json, 4000 steps, early stop on validation
loss, threshold tuned on validation). Used for the ablations, which are scored by experiments/fair_eval.py.
Resumable (probe checkpoint every 500 steps).

  python eval/fit_probe.py --model abl_full
Output: results/performance/<model>/probe_R.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval.probe as probe_mod  # noqa: E402
from eval.probe import fit_probe, split_fit_val  # noqa: E402
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
SPLIT = ROOT / "results" / "performance" / "dinov2_depth_fuse" / "split.json"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--gpu_frac", type=float, default=0.3)
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    limit_gpu(a.gpu_frac)
    probe_mod.VAL_CACHE_ON = False                   # low-memory PC: no GPU-resident validation cache
    out = ROOT / "results" / "performance" / a.model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "probe_R.pt").exists():
        print("probe exists")
        return 0
    shutil.copy(SPLIT, out / "split.json")
    model = get_model(a.model).cuda().eval()
    train = [Room(PACKS / v, "cuda", model.token_cache) for v in json.loads(SPLIT.read_text())["train"]]
    fit_rooms, val_rooms = split_fit_val(train)
    print(f"{a.model}: probe on {len(fit_rooms)} fit + {len(val_rooms)} validation rooms", flush=True)
    probe = fit_probe(model, fit_rooms, model.out_dim + model.query_dim, a.steps, 4, 2048, 128, 1e-3, 0, tag="R",
                      val_rooms=val_rooms, ckpt=out / "probe_R.partial.pt")
    torch.save(probe.state_dict(), out / "probe_R.pt")
    (out / "probe_R.partial.pt").unlink(missing_ok=True)
    print(f"saved {out / 'probe_R.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
