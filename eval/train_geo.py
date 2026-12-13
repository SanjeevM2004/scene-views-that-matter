#!/usr/bin/env python3
"""Train the geometry-distilled two-stream model (models/geo_stream.py) on the TRAIN rooms only.

Per batch of B rooms (student = 1..20 views, teacher = EMA copy of the model on all 100 views):
  depth   KL( sensor depth histogram || predicted depth distribution )   per patch of the student's views
          (sensor depth: TRAIN rooms only, as a target; the model never gets depth as input)
  geo     KL( teacher occupancy at x || student occupancy at x )          at random points on the teacher's rays
          teacher occupancy = surface / (surface + free) evidence from the TEACHER'S OWN estimated depth
          over 100 views; weighted by how much evidence the teacher has. The student fuses its seen
          geometry with the memory's prediction, so points hidden from its views must be predicted.
  byol    2 - 2 cos( predictor(student feature at x), teacher feature at x )
  keep    the seen maps stay close to DINOv2

No leakage: only Training packs are loaded (asserted); test-room depth is never read.

  python eval/train_geo.py --steps 3000 --batch 16 --resume
Outputs: checkpoints/dinov2_geostream/ model.pt, model_partial.pt, log.csv, training_curves.png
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.train_byol import room_views  # noqa: E402
from models import get_model  # noqa: E402
from utils.dataset import RoomDataset, collate_rooms, complete_packs, few_and_all, split_packs  # noqa: E402
from utils.depth import BINS  # noqa: E402
from utils.losses import keep_loss  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.rays import sample_ray_points  # noqa: E402

KEYS = ("depth", "absrel", "geo_seen", "geo_hidden", "byol", "keep")


def depth_loss(dl, target, mask):
    """dl (B,K,NB,Gh,Gw) logits, target (B,K,NB,Gh,Gw) histograms, mask (B,K) -> CE (= KL + const), abs-rel error."""
    logp = F.log_softmax(dl.float(), dim=2)
    t = target.float()
    ok = (t.sum(2) > 0.5) & mask[:, :, None, None]                       # valid patches of real views
    ce = -(t * logp).sum(2)[ok].mean()
    bins = torch.tensor(BINS, device=dl.device)[None, None, :, None, None]
    pred_d = (logp.exp() * bins).sum(2)[ok]
    true_d = (t * bins).sum(2)[ok]
    return ce, ((pred_d - true_d).abs() / true_d).mean()


def plot_log(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [r["step"] for r in rows]
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    panels = [(("depth", "#2a78d6", "depth CE"),), (("absrel", "#2a78d6", "depth abs-rel error"),),
              (("geo_seen", "#2a78d6", "points a student view covers"), ("geo_hidden", "#eb6834", "points no student view covers")),
              (("byol", "#2a78d6", "BYOL"),)]
    titles = ["Depth head: cross-entropy", "Depth head: |d - d*| / d*", "Geometry KL (student vs. teacher)",
              "BYOL feature loss"]
    for a, group, title in zip(ax, panels, titles):
        for key, col, lab in group:
            a.plot(s, [r[key] for r in rows], color=col, lw=1.8, label=lab)
        a.set_title(title, loc="left", fontsize=11)
        a.set_xlabel("step")
        a.grid(axis="y", color="#e4e3dc")
        if len(group) > 1:
            a.legend(frameon=False, fontsize=9)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="dinov2_geostream")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=12, help="rooms per batch (12 keeps VRAM headroom)")
    p.add_argument("--kmax_few", type=int, default=20)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--w_depth", type=float, default=1.0)
    p.add_argument("--w_geo", type=float, default=1.0)
    p.add_argument("--geo_warmup", type=int, default=300, help="steps over which the geometry KL is ramped in")
    p.add_argument("--lam", type=float, default=10.0, help="keep loss weight")
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_minutes", type=float, default=None, help="save partial and exit after this long")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    limit_gpu(0.85)
    torch.manual_seed(args.seed)
    device = "cuda"
    model = get_model(args.model, ckpt=None).to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    D = model.out_dim
    predictor = nn.Sequential(nn.Linear(D, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Linear(1024, D)).to(device)
    out = CHECKPOINTS / model.name
    out.mkdir(parents=True, exist_ok=True)

    train_packs, test_packs = split_packs(complete_packs(PACKS))
    test_ids = {q.name for q in test_packs}
    ae = hasattr(model, "zhead")                     # depth-AE model: distil the teacher's embedding, no depth KL
    ds = RoomDataset(train_packs, model.token_cache, device=device, labels=False, seed=args.seed, depth=True,
                     teacher_emb=ae, sampler=lambda P, rng: few_and_all(P, rng, args.kmax_few))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate_rooms)
    params = list(model.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rows, t0, step = [], time.time(), 0
    if args.resume and (out / "model_partial.pt").exists():
        ck = torch.load(out / "model_partial.pt", map_location=device)
        for obj, key in ((model, "model"), (teacher, "teacher"), (predictor, "predictor"), (opt, "opt"), (sched, "sched")):
            obj.load_state_dict(ck[key])
        rows, step = ck["rows"], ck["step"]
        print(f"resumed at step {step}", flush=True)
    print(f"geo-distillation {model.name}: {len(ds)} train rooms, batch {args.batch}, {args.steps} steps, "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M params", flush=True)

    model.train()
    while step < args.steps:
        for batch in loader:
            assert not test_ids & set(batch["video_id"]), "test room in a training batch"
            step += 1
            few, full = batch["few"], batch["all"]
            ramp = min(1.0, step / max(args.geo_warmup, 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                upd_s, L_s, c_s, dl_s = model.scene(few["tokens"], few["R"], few["C"], few["intr"], few["mask"])
                with torch.no_grad():
                    upd_t, L_t, c_t, dl_t = teacher.scene(full["tokens"], full["R"], full["C"], full["intr"], full["mask"])
                l_depth, absrel = depth_loss(dl_s, few["dhist"], few["mask"])
                if ae:   # 1 - cos(z_hat, z*) for both student embeddings; depth CE only monitored
                    ok = (few["dhist"].float().sum(2) > 0.5) & few["mask"][:, :, None, None]
                    zt = few["temb"].float()
                    l_depth = sum((1 - F.cosine_similarity(zz.float(), zt, dim=2))[ok].mean() for zz in model._z) / 2
                gs, gh, by = [], [], []
                for b in range(len(batch["video_id"])):
                    k = int(few["mask"][b].sum())
                    K = full["tokens"].shape[1]
                    X = sample_ray_points(full["R"][b], full["C"][b], full["intr"][b], args.points, generator=gen)
                    maps_s = few["tokens"][b, :k].float() + upd_s[b, :k].float()
                    o_s = model.point_all(maps_s, F.softmax(dl_s[b, :k].float(), 1), room_views(few, b, k), L_s[b], c_s[b], X)
                    with torch.no_grad():
                        maps_t = full["tokens"][b].float() + upd_t[b].float()
                        o_t = teacher.point_all(maps_t, F.softmax(dl_t[b].float(), 1), room_views(full, b, K), L_t[b], c_t[b], X)
                        q_t = ((o_t["S"] + 0.1) / (o_t["S"] + o_t["Fr"] + 0.2)).float()
                        w_t = (o_t["S"] + o_t["Fr"]).float().clamp(max=3) / 3
                    bce = F.binary_cross_entropy_with_logits(o_s["logit"].float(), q_t, reduction="none") * w_t
                    hid = o_s["n"][:, 0] == 0
                    gs.append(bce[~hid].sum() / w_t[~hid].sum().clamp(min=1e-3) if (~hid).any() else bce.new_zeros(()))
                    gh.append(bce[hid].sum() / w_t[hid].sum().clamp(min=1e-3) if hid.any() else bce.new_zeros(()))
                    by.append((2 - 2 * F.cosine_similarity(predictor(o_s["feat"]).float(), o_t["feat"].float(), dim=-1)).mean())
                l_geo = torch.stack(gs).mean() + torch.stack(gh).mean()
                l_byol = torch.stack(by).mean()
                keep = keep_loss(upd_s, few["tokens"], few["mask"])
                loss = args.w_depth * l_depth + ramp * args.w_geo * l_geo + l_byol + args.lam * keep
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tau = 1 - (1 - args.ema) * (math.cos(math.pi * step / args.steps) + 1) / 2
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(tau).add_(ps.detach(), alpha=1 - tau)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)
            rows.append({"step": step, "depth": l_depth.item(), "absrel": absrel.item(),
                         "geo_seen": torch.stack(gs).mean().item(), "geo_hidden": torch.stack(gh).mean().item(),
                         "byol": l_byol.item(), "keep": keep.item()})
            if step % 50 == 0 or step == 1:
                w = rows[-50:]
                print(f"  step {step}/{args.steps}  " + "  ".join(f"{k} {np.mean([r[k] for r in w]):.4f}" for k in KEYS)
                      + f"  ({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            if step % 250 == 0:
                torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(),
                            "predictor": predictor.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rows": rows, "step": step, "args": vars(args)}, out / "model_partial.pt")
            if args.max_minutes and time.time() - t0 > 60 * args.max_minutes and step < args.steps:
                torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(),
                            "predictor": predictor.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rows": rows, "step": step, "args": vars(args)}, out / "model_partial.pt")
                print(f"time limit: saved partial at step {step}", flush=True)
                return 0
            if step >= args.steps:
                break
    model.eval()
    torch.save({"model": model.state_dict(), "args": vars(args), "train_videos": [q.name for q in train_packs]},
               out / "model.pt")
    with open(out / "log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    smooth = [{**r, **{k: float(np.mean([q[k] for q in rows[max(0, i - 49):i + 1]])) for k in KEYS}}
              for i, r in enumerate(rows)]
    plot_log(smooth, out / "training_curves.png")
    print(f"saved {out}  ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
