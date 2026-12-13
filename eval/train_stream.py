#!/usr/bin/env python3
"""Train the STREAMING model (models/stream.py) on the TRAIN rooms only.

Per batch of rooms: the student streams 1..20 views (one at a time, in pool order); an EMA copy of the model
(the teacher) streams all 100 views. Losses:
  depth   KL( sensor depth histogram || predicted depth ) for every view the student streamed (train rooms only)
  geo     KL( teacher occupancy || student occupancy ) at random points on the teacher's camera rays; teacher
          occupancy = surface / (surface + free) evidence in ITS grid (from its own estimated depth, 100 views)
  sem     2 - 2 cos( student memory feature at x, DINOv2 features at x averaged over the 100 views that see x )
          (puts what the views show, incl. semantics, into the fixed-size memory)
No leakage: Training packs only (asserted); test-room depth is never read.

  python eval/train_stream.py --steps 3000 --batch 12 --resume
Outputs: checkpoints/dinov2_stream/ model.pt, model_partial.pt, log.csv, training_curves.png
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.train_geo import depth_loss  # noqa: E402
from models import get_model  # noqa: E402
from utils.dataset import RoomDataset, collate_rooms, complete_packs, few_and_all, split_packs  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS  # noqa: E402
from utils.rays import sample_ray_points  # noqa: E402
from utils.room import Views  # noqa: E402
from utils.sampling import sample_maps  # noqa: E402

KEYS = ("depth", "absrel", "geo_ev", "geo_noev", "sem")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--kmax_few", type=int, default=20)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--geo_warmup", type=int, default=300)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    limit_gpu(0.85)
    torch.manual_seed(args.seed)
    device = "cuda"
    model = get_model("dinov2_stream", ckpt=None).to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    out = CHECKPOINTS / model.name
    out.mkdir(parents=True, exist_ok=True)
    train_packs, test_packs = split_packs(complete_packs(PACKS))
    test_ids = {q.name for q in test_packs}
    ds = RoomDataset(train_packs, model.token_cache, device=device, labels=False, seed=args.seed, depth=True,
                     sampler=lambda P, rng: few_and_all(P, rng, args.kmax_few))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate_rooms)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rows, t0, step = [], time.time(), 0
    if args.resume and (out / "model_partial.pt").exists():
        ck = torch.load(out / "model_partial.pt", map_location=device)
        for obj, key in ((model, "model"), (teacher, "teacher"), (opt, "opt"), (sched, "sched")):
            obj.load_state_dict(ck[key])
        rows, step = ck["rows"], ck["step"]
        print(f"resumed at step {step}", flush=True)
    print(f"streaming model: {len(ds)} train rooms, batch {args.batch}, {args.steps} steps, "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M params", flush=True)

    model.train()
    while step < args.steps:
        for batch in loader:
            assert not test_ids & set(batch["video_id"]), "test room in a training batch"
            step += 1
            few, full = batch["few"], batch["all"]
            ramp = min(1.0, step / max(args.geo_warmup, 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                st_s, dls = model.stream(few["tokens"], few["R"], few["C"], few["intr"], few["mask"])
                l_depth, absrel = depth_loss(torch.stack(dls, 1), few["dhist"], few["mask"])
                with torch.no_grad():
                    st_t, _ = teacher.stream(full["tokens"], full["R"], full["C"], full["intr"])
                ge, gn, sm = [], [], []
                K = full["tokens"].shape[1]
                for b in range(len(batch["video_id"])):
                    X = sample_ray_points(full["R"][b], full["C"][b], full["intr"][b], args.points, generator=gen)
                    o_s = model.point_all(st_s, b, X)
                    with torch.no_grad():
                        o_t = teacher.point_all(st_t, b, X)
                        q_t = ((o_t["S"] + 0.1) / (o_t["S"] + o_t["Fr"] + 0.2)).float()
                        w_t = (o_t["S"] + o_t["Fr"]).float().clamp(max=3) / 3
                        vw = Views(None, full["R"][b], full["C"][b], full["intr"][b], np.arange(K))
                        feat, valid, _ = sample_maps(full["tokens"][b].float(), vw, X)
                        mv = valid[..., None].float()
                        target = (feat * mv).sum(0) / mv.sum(0).clamp(min=1)          # 100-view DINOv2 at x
                        seen100 = valid.any(0)
                    bce = F.binary_cross_entropy_with_logits(o_s["logit"].float(), q_t, reduction="none") * w_t
                    has_ev = (o_s["S"] + o_s["Fr"]).detach() > 1e-3                    # student has evidence at x
                    ge.append(bce[has_ev].sum() / w_t[has_ev].sum().clamp(min=1e-3) if has_ev.any() else bce.new_zeros(()))
                    gn.append(bce[~has_ev].sum() / w_t[~has_ev].sum().clamp(min=1e-3) if (~has_ev).any() else bce.new_zeros(()))
                    cos = F.cosine_similarity(o_s["feat"].float(), target.float(), dim=-1)
                    sm.append((2 - 2 * cos[seen100]).mean() if seen100.any() else cos.new_zeros(()))
                l_geo = torch.stack(ge).mean() + torch.stack(gn).mean()
                l_sem = torch.stack(sm).mean()
                loss = l_depth + ramp * l_geo + l_sem
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tau = 1 - (1 - args.ema) * (math.cos(math.pi * step / args.steps) + 1) / 2
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(tau).add_(ps.detach(), alpha=1 - tau)
            rows.append({"step": step, "depth": l_depth.item(), "absrel": absrel.item(), "geo_ev": torch.stack(ge).mean().item(),
                         "geo_noev": torch.stack(gn).mean().item(), "sem": l_sem.item()})
            if step % 50 == 0 or step == 1:
                w = rows[-50:]
                print(f"  step {step}/{args.steps}  " + "  ".join(f"{k} {np.mean([r[k] for r in w]):.4f}" for k in KEYS)
                      + f"  ({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            if step % 250 == 0:
                torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "rows": rows, "step": step, "args": vars(args)},
                           out / "model_partial.pt")
            if step >= args.steps:
                break
    model.eval()
    torch.save({"model": model.state_dict(), "args": vars(args), "train_videos": [q.name for q in train_packs]},
               out / "model.pt")
    with open(out / "log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"saved {out}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
