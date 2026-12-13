#!/usr/bin/env python3
"""Inspect radius/coverage choices using TRAINING visibility only; no model or depth reads.

python analysis/depth_attention_targets.py --rooms 20 --ks 1,5,10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.dataset import complete_packs, split_packs
from utils.hidden_targets import first_observation, prefix_plan
from utils.paths import PACKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rooms", type=int, default=20)
    p.add_argument("--ks", default="1,5,10")
    p.add_argument("--radii", default="0,0.2,0.4,0.6,1.0")
    p.add_argument("--coverages", default="1,0.95")
    args = p.parse_args()
    train, _ = split_packs(complete_packs(PACKS))
    rooms = []
    for pack in train[:args.rooms]:
        with np.load(pack / "pack.npz") as z:
            P = len(z["names"])
            rooms.append((z["occ"], first_observation(z["occ_vis_ptr"], z["occ_vis_idx"], len(z["occ"]), P), P))
    if not rooms:
        p.error("no training rooms")
    print(f"Training rooms: {len(rooms)}; exact prefix closure may include distant surface")
    print("radius coverage student_k median_teacher_k full_pool_pct mean_near_hidden mean_distant_extra")
    for radius in map(float, args.radii.split(",")):
        for coverage in map(float, args.coverages.split(",")):
            for k in map(int, args.ks.split(",")):
                plans = [prefix_plan(occ, first, min(k, P), radius, coverage) for occ, first, P in rooms]
                ts = [plan["teacher_k"] for plan in plans]
                full = np.mean([t == room[2] for t, room in zip(ts, rooms)]) * 100
                near = np.mean([plan["near_hidden"] for plan in plans])
                extra = np.mean([plan["distant_extra"] for plan in plans])
                print(f"{radius:.2f} {coverage:.2f} {k} {np.median(ts):.1f} {full:.1f} {near:.0f} {extra:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
