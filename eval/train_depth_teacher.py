#!/usr/bin/env python3
"""Stage 1: train the sensor-depth teacher encoder (models/depth_teacher.py) on TRAINING rooms, freeze it,
and cache its embeddings z* for every training frame.

Objective (autoencoder): decode(encode(sensor depth)) must reproduce each patch's depth histogram (CE = KL +
const), plus a VICReg-style variance term so the embedding cannot shrink. A few validation rooms (from the
training split) report reconstruction quality. Test-room depth is never read.

  python eval/train_depth_teacher.py --steps 3000
Outputs: checkpoints/depth_teacher/model.pt; <train pack>/depth_teacher64.npy (P, 64, 14, 18) float16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.depth_teacher import EMB, DepthTeacher  # noqa: E402
from utils.dataset import complete_packs, split_packs  # noqa: E402
from utils.depth import BINS, depth_hist, sensor_depth  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS  # noqa: E402

CACHE = f"depth_teacher{EMB}.npy"


def absrel(logits, hist):
    b = torch.tensor(BINS, device=logits.device)
    ok = hist.sum(-1) > 0.5
    pd = (logits.softmax(-1) * b).sum(-1)[ok]
    td = (hist * b).sum(-1)[ok]
    return ((pd - td).abs() / td).mean().item()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--frames", type=int, default=32, help="frames per step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    limit_gpu(0.85)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    train, _ = split_packs(complete_packs(PACKS))
    for q in train:
        assert json.loads((q / "meta.json").read_text())["split"] == "Training"
    val, fit = train[::20], [q for i, q in enumerate(train) if i % 20]
    print(f"depth teacher: {len(fit)} fit rooms, {len(val)} validation rooms (training split)", flush=True)
    t0 = time.time()
    D = {q: torch.from_numpy(sensor_depth(q)).half() for q in train}                     # CPU, ~1 GB total
    Hs = {q: torch.from_numpy(depth_hist(q)).half() for q in train}                       # (P, 32, 14, 18)
    print(f"loaded depth of {len(train)} rooms ({time.time() - t0:.0f}s)", flush=True)
    model = DepthTeacher().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)

    def batch(rooms, n):
        qs = [rooms[i] for i in rng.integers(len(rooms), size=n)]
        fs = [int(rng.integers(len(D[q]))) for q in qs]
        d = torch.stack([D[q][f] for q, f in zip(qs, fs)]).float().to(dev)
        h = torch.stack([Hs[q][f] for q, f in zip(qs, fs)]).float().to(dev).permute(0, 2, 3, 1)   # (n,14,18,32)
        return d, h

    for step in range(1, args.steps + 1):
        d, h = batch(fit, args.frames)
        z = model.encode(d).permute(0, 2, 3, 1)                                           # (n,14,18,64)
        logits = model.decode(z)
        ok = h.sum(-1) > 0.5
        ce = -(h * logits.log_softmax(-1)).sum(-1)[ok].mean()
        std = z.reshape(-1, EMB).std(0)
        var = F.relu(1 - std).mean()                                                      # VICReg variance
        loss = ce + var
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                dv, hv = batch(val, 64)
                lv = model.decode(model.encode(dv).permute(0, 2, 3, 1))
            print(f"  step {step}/{args.steps}  ce {ce.item():.4f}  var {var.item():.4f}  "
                  f"val abs-rel {absrel(lv, hv):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    out = CHECKPOINTS / "depth_teacher"
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "model.pt")
    with torch.no_grad():                                                                  # cache z* per frame
        for q in train:
            z = torch.cat([model.encode(D[q][s:s + 50].float().to(dev)).half().cpu() for s in range(0, len(D[q]), 50)])
            np.save(q / CACHE, z.numpy())
    print(f"saved {out}, cached {CACHE} for {len(train)} training rooms ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
