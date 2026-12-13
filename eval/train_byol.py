#!/usr/bin/env python3
"""BYOL training of the two-stream model (models/two_stream.py) on the TRAIN rooms only, no labels.

Per batch of B rooms:
  student  = the model on a few views of the room (k = 1..20)           online network, gets gradients
  teacher  = EMA copy of the model on all 100 views of the room           no gradients
  points   = random 3D points on the teacher's camera rays (poses only, utils/rays.py)
  loss     = BYOL:  2 - 2 cos( predictor(f_student(x)), f_teacher(x) )   averaged over points
             (points no student view covers are "not in the k views but in the 100 views")
           + lam * keep(update of the student's seen maps)               the seen stream keeps reading DINOv2

No leakage: only Training packs are loaded (asserted), labels are never loaded, test rooms are not touched.

  python eval/train_byol.py --steps 2000 --batch 16
Outputs: results/training/dinov2_twostream/ model.pt, model_partial.pt, log.csv, training_curves.png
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
from models import get_model  # noqa: E402
from utils.dataset import RoomDataset, collate_rooms, complete_packs, few_and_all, split_packs  # noqa: E402
from utils.losses import keep_loss  # noqa: E402
from utils.paths import PACKS, RESULTS  # noqa: E402
from utils.rays import sample_ray_points  # noqa: E402
from utils.room import Views  # noqa: E402


def room_views(v: dict, b: int, k: int) -> Views:
    return Views(None, v["R"][b, :k], v["C"][b, :k], v["intr"][b, :k], np.arange(k))


def plot_log(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [r["step"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    panels = [(("loss_seen", "#2a78d6", "points a student view covers"),
               ("loss_hidden", "#eb6834", "points no student view covers")), (("keep", "#2a78d6", "keep"),),
              (("cos_hidden", "#eb6834", "hidden"), ("cos_seen", "#2a78d6", "seen"))]
    titles = ["BYOL loss (2 - 2 cos)", "keep: relative change of seen maps", "cos(student, teacher)"]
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
    p.add_argument("--model", default="dinov2_twostream")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--kmax_few", type=int, default=20)
    p.add_argument("--points", type=int, default=1024, help="3D points per room per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lam", type=float, default=10.0, help="weight of the keep loss")
    p.add_argument("--ema", type=float, default=0.996, help="base EMA momentum of the teacher (-> 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from model_partial.pt (after an interruption)")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    torch.manual_seed(args.seed)
    device = "cuda"
    model = get_model(args.model, ckpt=None).to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    D = model.out_dim
    predictor = nn.Sequential(nn.Linear(D, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Linear(1024, D)).to(device)
    out = RESULTS / "training" / model.name
    out.mkdir(parents=True, exist_ok=True)

    train_packs, test_packs = split_packs(complete_packs(PACKS))
    test_ids = {q.name for q in test_packs}
    ds = RoomDataset(train_packs, model.token_cache, device=device, labels=False, seed=args.seed,
                     sampler=lambda P, rng: few_and_all(P, rng, args.kmax_few))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate_rooms)
    params = list(model.parameters()) + list(predictor.parameters())
    print(f"BYOL {model.name}: {len(ds)} train rooms, batch {args.batch}, {args.steps} steps, "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M model params", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rows, t0, step = [], time.time(), 0
    if args.resume and (out / "model_partial.pt").exists():
        ck = torch.load(out / "model_partial.pt", map_location=device)
        model.load_state_dict(ck["model"])
        teacher.load_state_dict(ck["teacher"])
        predictor.load_state_dict(ck["predictor"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rows, step = ck["rows"], ck["step"]
        print(f"resumed at step {step}", flush=True)
    model.train()
    while step < args.steps:
        for batch in loader:
            assert not test_ids & set(batch["video_id"]), "test room in a training batch"
            step += 1
            few, full = batch["few"], batch["all"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                upd_s, L_s, c_s = model.scene(few["tokens"], few["R"], few["C"], few["intr"], few["mask"])
                with torch.no_grad():
                    upd_t, L_t, c_t = teacher.scene(full["tokens"], full["R"], full["C"], full["intr"], full["mask"])
                ls, lh, cs_, ch_, frac = [], [], [], [], []
                for b in range(len(batch["video_id"])):
                    k = int(few["mask"][b].sum())
                    X = sample_ray_points(full["R"][b], full["C"][b], full["intr"][b], args.points, generator=gen)
                    maps_s = few["tokens"][b, :k].float() + upd_s[b, :k].float()
                    f_s, _, n_s = model.fused(maps_s, room_views(few, b, k), L_s[b], c_s[b], X)
                    with torch.no_grad():
                        maps_t = full["tokens"][b].float() + upd_t[b].float()
                        f_t, _, _ = teacher.fused(maps_t, room_views(full, b, full["tokens"].shape[1]), L_t[b], c_t[b], X)
                    cos = F.cosine_similarity(predictor(f_s).float(), f_t.float(), dim=-1)
                    hid = n_s[:, 0] == 0
                    ls.append((2 - 2 * cos[~hid]).mean() if (~hid).any() else cos.new_zeros(()))
                    lh.append((2 - 2 * cos[hid]).mean() if hid.any() else cos.new_zeros(()))
                    cs_.append(cos[~hid].mean().item() if (~hid).any() else np.nan)
                    ch_.append(cos[hid].mean().item() if hid.any() else np.nan)
                    frac.append(hid.float().mean().item())
                loss_seen, loss_hidden = torch.stack(ls).mean(), torch.stack(lh).mean()
                keep = keep_loss(upd_s, few["tokens"], few["mask"])
                loss = loss_seen + loss_hidden + args.lam * keep
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tau = 1 - (1 - args.ema) * (math.cos(math.pi * step / args.steps) + 1) / 2   # BYOL schedule
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(tau).add_(ps.detach(), alpha=1 - tau)
            rows.append({"step": step, "loss_seen": loss_seen.item(), "loss_hidden": loss_hidden.item(),
                         "keep": keep.item(), "cos_seen": float(np.nanmean(cs_)), "cos_hidden": float(np.nanmean(ch_)),
                         "frac_hidden": float(np.mean(frac)), "tau": tau})
            if step % 50 == 0 or step == 1:
                w = rows[-50:]
                f = lambda key: np.nanmean([r[key] for r in w])
                print(f"  step {step}/{args.steps}  seen {f('loss_seen'):.4f}  hidden {f('loss_hidden'):.4f}  "
                      f"keep {f('keep'):.5f}  cos s/h {f('cos_seen'):.3f}/{f('cos_hidden'):.3f}  "
                      f"hidden pts {f('frac_hidden'):.2f}  ({time.time() - t0:.0f}s, "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            if step % 250 == 0:   # everything needed to resume
                torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(),
                            "predictor": predictor.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rows": rows, "step": step, "args": vars(args)}, out / "model_partial.pt")
            if step >= args.steps:
                break
    model.eval()
    torch.save({"model": model.state_dict(), "args": vars(args), "train_videos": [q.name for q in train_packs]},
               out / "model.pt")
    with open(out / "log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    keys = ("loss_seen", "loss_hidden", "keep", "cos_seen", "cos_hidden")
    smooth = [{**r, **{k: float(np.nanmean([q[k] for q in rows[max(0, i - 49):i + 1]])) for k in keys}}
              for i, r in enumerate(rows)]
    plot_log(smooth, out / "training_curves.png")
    print(f"saved {out}  ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
