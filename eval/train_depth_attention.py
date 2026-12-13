#!/usr/bin/env python3
"""Train depth-guided streaming fusion with adaptive hidden-region teacher targets.

Training-room sensor depth supervises depth embeddings through a histogram decoder.
EMA teacher features/geometry use an expanded view prefix. Seen and hidden ground-
truth occupancy are supervised explicitly; this experiment is NOT self-supervised.
Evaluation code and labels are unchanged. See docs/depth_attention.md.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.train_geo import depth_loss
from models import get_model
from utils.dataset import complete_packs, split_packs
from utils.features import ensure_tokens
from utils.gpu import limit_gpu
from utils.hidden_targets import (
    HiddenTargetDataset,
    collate_hidden_targets,
)
from utils.paths import CHECKPOINTS, PACKS


def train_batch(model, teacher, predictor, batch, ramp=1.0, w_depth=1.0, w_geo=1.0,
                w_occ=1.0, w_byol=1.0, w_emb=1.0):
    """One differentiable batch; labels affect losses only, never either encoder."""
    few, full = batch["few"], batch["all"]
    student, dls = model.stream(few["tokens"], few["R"], few["C"], few["intr"], few["mask"])
    l_depth, absrel = depth_loss(torch.stack(dls, 1), few["dhist"], few["mask"])
    l_emb = l_depth.new_zeros(())
    if hasattr(model, "to_teacher") and "temb" in few:      # distil the sensor-depth teacher's embedding space
        zs = torch.stack(model._embs, 1).float()             # (B, K, 64, Gh, Gw)
        zt = few["temb"].float()
        valid = (few["dhist"].float().sum(2) > 0.5) & few["mask"][:, :, None, None]
        l_emb = (1 - F.cosine_similarity(zs, zt, dim=2))[valid].mean()
    with torch.no_grad():
        target, _ = teacher.stream(full["tokens"], full["R"], full["C"], full["intr"], full["mask"])
    terms = {key: [] for key in ("occ_seen", "occ_hidden", "geo", "byol", "byol_hidden")}
    for b in range(len(batch["video_id"])):
        X, y, hidden = (batch["questions"][key][b] for key in ("X", "y", "hidden"))
        out = model.point_all(student, b, X)
        with torch.no_grad():
            ref = teacher.point_all(target, b, X)
            q = (ref["S"] + 0.1) / (ref["S"] + ref["Fr"] + 0.2)
            weight = (ref["S"] + ref["Fr"]).clamp(max=3) / 3
        bce = F.binary_cross_entropy_with_logits(out["logit"].float(), y.float(), reduction="none")
        for key, mask in (("occ_seen", ~hidden), ("occ_hidden", hidden)):
            terms[key].append(bce[mask].mean() if mask.any() else bce.sum() * 0)
        geo = F.binary_cross_entropy_with_logits(out["logit"].float(), q.float(), reduction="none")
        terms["geo"].append((geo * weight).sum() / weight.sum().clamp(min=1e-3))
        cos = 2 - 2 * F.cosine_similarity(predictor(out["feat"]).float(), ref["feat"].float(), dim=-1)
        # Give hidden surface feature targets their own weight, not just whatever fraction was sampled.
        hidden_surface = hidden & (y > 0.5)
        terms["byol"].append(cos.mean())
        terms["byol_hidden"].append(cos[hidden_surface].mean() if hidden_surface.any() else cos.sum() * 0)
    losses = {key: torch.stack(values).mean() for key, values in terms.items()}
    loss = (w_depth * l_depth + w_emb * l_emb + ramp * w_geo * losses["geo"]
            + w_occ * (losses["occ_seen"] + losses["occ_hidden"])
            + w_byol * (losses["byol"] + losses["byol_hidden"]))
    stats = {"loss": loss.detach().item(), "depth": l_depth.detach().item(), "absrel": absrel.detach().item(),
             "emb": l_emb.detach().item(),
             **{key: value.detach().item() for key, value in losses.items()}}
    for key in ("student_k", "teacher_k", "near_hidden", "union_hidden", "distant_extra"):
        stats[key] = float(np.mean([p[key] for p in batch["plans"]]))
    stats["hidden_surface_questions"] = float(((batch["questions"]["y"] > 0.5)
                                              & batch["questions"]["hidden"]).sum(1).float().mean())
    return loss, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--kmax_few", type=int, default=10)
    p.add_argument("--radius", type=float, default=0.6, help="training-only hidden-surface neighborhood, metres")
    p.add_argument("--teacher_mode", choices=("adaptive", "full"), default="adaptive")
    p.add_argument("--target_coverage", type=float, default=1.0,
                   help="fraction of nearby hidden surface the teacher must cover; 1 = original all-voxels rule")
    p.add_argument("--spatial_scale", type=float, default=0.6, help="predicted-geometry attention bias scale, metres")
    p.add_argument("--no_geometry_prior", action="store_true")
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--geo_warmup", type=int, default=300)
    p.add_argument("--ema", type=float, default=0.996)
    for key in ("depth", "geo", "occ", "byol", "emb"):
        p.add_argument(f"--w_{key}", type=float, default=1.0)
    p.add_argument("--model", default="dinov2_depth_attention",
                   choices=("dinov2_depth_attention", "dinov2_depth_distill"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default="dinov2_depth_attention", help="separate checkpoint folder for each ablation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_minutes", type=float, default=0,
                   help="save a partial checkpoint and exit after this many minutes (0 = run to the end)")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.steps < 1 or args.batch < 1 or not 0 <= args.ema < 1:
        p.error("steps/batch must be positive and ema must be in [0, 1)")
    if not 0 < args.target_coverage <= 1 or args.radius < 0 or args.spatial_scale <= 0:
        p.error("target_coverage must be in (0, 1], radius >= 0 and spatial_scale > 0")
    if Path(args.run).name != args.run or args.run in (".", ".."):
        p.error("run must be a folder name, not a path")
    out = CHECKPOINTS / args.run
    partial = out / "model_partial.pt"
    if (out / "model.pt").exists():
        p.error("completed model.pt already exists; choose a new --run")
    if partial.exists() and not args.resume:
        p.error("partial checkpoint exists; use --resume or a new --run")
    if args.resume and not partial.exists():
        p.error("no partial checkpoint to resume")
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        limit_gpu(0.85)
    model = get_model(args.model, ckpt=None, geometry_prior=not args.no_geometry_prior,
                      spatial_scale=args.spatial_scale).to(args.device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    predictor = nn.Sequential(nn.Linear(model.D, 1024), nn.LayerNorm(1024), nn.GELU(),
                              nn.Linear(1024, model.D)).to(args.device)
    train, test = split_packs(complete_packs(PACKS))
    if not train:
        p.error("no complete training room packs")
    ensure_tokens(model, train, args.device)
    ds = HiddenTargetDataset(train, model.token_cache, device=args.device, seed=args.seed,
                             kmax=args.kmax_few, radius=args.radius, points=args.points,
                             teacher_mode=args.teacher_mode, target_coverage=args.target_coverage,
                             teacher_emb=args.model == "dinov2_depth_distill")
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate_hidden_targets)
    params = list(model.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    # Cosine schedule also supports tiny smoke runs (OneCycle's warm-up can be singular).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rows, step, started = [], 0, time.time()
    if args.resume:
        ck = torch.load(partial, map_location=args.device, weights_only=False)
        skip = ("resume", "max_minutes")
        if {k: v for k, v in ck["args"].items() if k not in skip} != {k: v for k, v in vars(args).items() if k not in skip}:
            p.error("resume configuration differs from checkpoint (including total steps)")
        if ck["train_videos"] != [q.name for q in train]:
            p.error("training rooms differ from checkpoint")
        for obj, key in ((model, "model"), (teacher, "teacher"), (predictor, "predictor"),
                         (opt, "opt"), (sched, "sched")):
            obj.load_state_dict(ck[key])
        rows, step = ck["rows"], ck["step"]
        ds.rng.bit_generator.state = ck["dataset_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if args.device == "cuda":
            torch.cuda.set_rng_state_all([r.cpu() for r in ck["cuda_rng"]])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"depth attention: {len(train)} train rooms, radius {args.radius} m, teacher {args.teacher_mode}, "
          f"{args.steps} steps, device {args.device}", flush=True)
    test_ids = {q.name for q in test}
    model.train()

    def save_partial():
        torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(),
                    "predictor": predictor.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rows": rows, "step": step, "args": vars(args), "train_videos": [q.name for q in train],
                    "dataset_rng": ds.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda" else []}, partial)

    while step < args.steps:
        for batch in loader:
            assert not test_ids & set(batch["video_id"]), "test room in training batch"
            ramp = min(1.0, (step + 1) / max(args.geo_warmup, 1))
            with torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda" else nullcontext():
                loss, stats = train_batch(model, teacher, predictor, batch, ramp,
                                          args.w_depth, args.w_geo, args.w_occ, args.w_byol, args.w_emb)
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):                         # a bad batch is skipped, never crashes a long run
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if torch.isfinite(gn):
                    opt.step()
                else:
                    opt.zero_grad(set_to_none=True)
                    print(f"  step {step + 1}: non-finite gradient, skipped", flush=True)
            else:
                print(f"  step {step + 1}: non-finite loss, skipped", flush=True)
            sched.step()
            step += 1
            tau = 1 - (1 - args.ema) * (math.cos(math.pi * step / args.steps) + 1) / 2
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(tau).add_(ps.detach(), alpha=1 - tau)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)
            rows.append({"step": step, **stats})
            if step == 1 or step % 50 == 0:
                print(f"  step {step}/{args.steps} loss {stats['loss']:.4f} depth {stats['depth']:.4f} "
                      f"absrel {stats['absrel']:.3f} emb {stats['emb']:.3f} "
                      f"hidden {stats['occ_hidden']:.4f} k {stats['student_k']:.1f}->{stats['teacher_k']:.1f} "
                      f"({time.time() - started:.0f}s)", flush=True)
            if step % 100 == 0 or step == args.steps:
                save_partial()
                with open(out / "log.csv", "w", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            if step >= args.steps:
                break
            if args.max_minutes and time.time() - started > 60 * args.max_minutes:
                save_partial()
                print(f"time budget reached at step {step}: partial checkpoint saved, resume to continue", flush=True)
                return 0
    torch.save({"model": model.eval().state_dict(), "args": vars(args),
                "train_videos": [q.name for q in train]}, out / "model.pt")
    ds.close()
    print(f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
