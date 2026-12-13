#!/usr/bin/env python3
"""Train the paper-faithful baselines (models/faithful.py) on the TRAIN rooms with their own losses.

Each step: one random training room per batch slot, k frames sampled from its 100-frame pool, and the model
gets ONLY those k frames (tokens; no poses, no depth). No teacher, no extra frames, no occupancy, no BYOL.
  vggt     k ~ U{2..24} frames, random order (frame 1 = world), AdamW peak 2e-4, cosine, 5% warmup
  cut3r    time order; k = 4 for the first 30% of steps, then k ~ U{4..16}; raymap query p = 0.2; lr 1e-4
  point3r  time order; k = 5 without memory fusion for the first third, then k = 8 with fusion; lr 5e-5
Paper budgets (64 A100 x 9 days etc.) are out of reach; all three get the same steps as our model (4500).

  python eval/train_faithful.py --model vggt --steps 4500 --resume --max_minutes 9
Outputs: checkpoints/<name>/model.pt, model_partial.pt, log.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.faithful import FAITHFUL  # noqa: E402
from utils.dataset import complete_packs, split_packs  # noqa: E402
from utils.faithful import Rooms, collate, ground_truth, raymaps, stream_loss, vggt_loss  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS  # noqa: E402

LR = {"vggt": 2e-4, "cut3r": 1e-4, "point3r": 5e-5}
BATCH = {"vggt": 4, "cut3r": 4, "point3r": 2}   # point3r: 2 (memory of this PC)


def frames_for(kind: str, step: int, steps: int, rng) -> tuple[int, bool]:
    """-> (k, fusion on)."""
    if kind == "vggt":
        return int(rng.integers(2, 25)), True
    if kind == "cut3r":
        return (4 if step < 0.3 * steps else int(rng.integers(4, 17))), True
    return (5, False) if step < steps / 3 else (8, True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(LR), required=True)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_minutes", type=float, default=None)
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    limit_gpu(0.85)
    torch.manual_seed(a.seed)
    name = f"{a.model}_faithful"
    model = FAITHFUL[name]().cuda()
    B = a.batch or BATCH[a.model]
    out = CHECKPOINTS / name
    out.mkdir(parents=True, exist_ok=True)
    train_packs, test_packs = split_packs(complete_packs(PACKS))
    test_ids = {q.name for q in test_packs}
    rooms = Rooms(train_packs, depth=True)
    assert not test_ids & {q.name for q in rooms.packs}
    opt = torch.optim.AdamW(model.parameters(), lr=LR[a.model], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR[a.model], total_steps=a.steps, pct_start=0.05,
                                                anneal_strategy="cos")
    rng = np.random.default_rng(a.seed)
    rows, step, t0 = [], 0, time.time()
    if a.resume and (out / "model_partial.pt").exists():
        ck = torch.load(out / "model_partial.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rows, step = ck["rows"], ck["step"]
        rng = np.random.default_rng([a.seed, step])
        print(f"resumed at step {step}", flush=True)
    print(f"{name}: {len(rooms.packs)} train rooms, batch {B}, {a.steps} steps, "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M params", flush=True)

    def save(path, final=False):
        d = {"model": model.state_dict(), "rows": rows, "step": step, "args": vars(a)}
        if not final:
            d.update(opt=opt.state_dict(), sched=sched.state_dict())
        torch.save(d, path)

    model.train()
    while step < a.steps:
        step += 1
        k, fuse = frames_for(a.model, step, a.steps, rng)
        ok = np.flatnonzero(np.array(rooms.n_frames) >= k)
        ns = rng.choice(ok, B, replace=False)
        sets = [rng.choice(rooms.n_frames[n], k, replace=False) for n in ns]
        if a.model != "vggt":
            sets = [rooms.time_order(n, S) for n, S in zip(ns, sets)]
        b = collate([rooms.item(n, S) for n, S in zip(ns, sets)])
        gt = ground_truth(b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.model == "vggt":
                L = vggt_loss(model(b["tokens"]), gt)
            elif a.model == "cut3r":
                is_ray = rng.random(k) < 0.2
                is_ray[0] = False
                L = stream_loss(model(b["tokens"], raymaps(gt, b["intr"]), is_ray), gt)
            else:
                parts = []
                for i in range(B):
                    o = model(b["tokens"][i:i + 1], fuse=fuse)
                    parts.append(stream_loss(o, {key: v[i:i + 1] for key, v in gt.items()}))
                L = {key: sum(q[key] for q in parts) / B for key in parts[0]}
        opt.zero_grad()
        L["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        rows.append({"step": step, "k": k, **{key: float(v) for key, v in L.items()}})
        if step % 50 == 0 or step == 1:
            w = rows[-50:]
            print(f"  step {step}/{a.steps} " + " ".join(f"{key} {np.mean([r[key] for r in w]):.4f}"
                                                         for key in L) +
                  f" ({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
        if step % 250 == 0:
            save(out / "model_partial.pt")
        if a.max_minutes and time.time() - t0 > 60 * a.max_minutes and step < a.steps:
            save(out / "model_partial.pt")
            print(f"time limit: saved partial at step {step}", flush=True)
            return 0
    model.eval()
    save(out / "model.pt", final=True)
    with open(out / "log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[-1]))
        wr.writeheader()
        wr.writerows(r for r in rows if set(r) == set(rows[-1]))
    print(f"saved {out} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
