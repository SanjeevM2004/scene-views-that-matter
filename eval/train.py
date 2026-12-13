#!/usr/bin/env python3
"""Train a scene model on the TRAIN rooms only (self-supervised, no labels), then save it.

Objective, per batch of B rooms (each room gives two view sets, utils/dataset.py few_and_all):
  few  = 1..10 views of the room          all = all 100 pool views of the room
  InfoNCE(z_few, z_all)    same room = positive pair; every other room in the batch = negative
  + lam * keep(maps_all, tokens_all)    the 100-view representation must stay close to the original
                                         DINOv2 tokens (relative squared change, utils/losses.py)

No leakage: only Training-split packs are loaded (asserted); labels are not loaded (labels=False);
test rooms are touched only AFTER training, for the retrieval report (no gradients, no model selection).

  python eval/train.py --model dinov2_fusion --steps 3000 --batch 16
Outputs: results/training/<model>/ model.pt, log.csv, train_report.json, training_curves.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import get_model  # noqa: E402
from utils.dataset import RoomDataset, collate_rooms, complete_packs, few_and_all, split_packs  # noqa: E402
from utils.features import ensure_tokens  # noqa: E402
from utils.losses import info_nce, keep_loss  # noqa: E402
from utils.paths import PACKS, RESULTS  # noqa: E402


def run_views(model, v):
    return model.fuse(v["tokens"], v["R"], v["C"], v["intr"], v["mask"])


@torch.no_grad()
def retrieval_report(model, packs, device, ks=(1, 3, 10)) -> dict:
    """For each k: embed the first k views of every room and all 100 views of every room; top-1 accuracy of
    finding the right room among these rooms, and how much the maps moved (keep) at k and at 100."""
    rooms = RoomDataset(packs, model.token_cache, device=device).rooms
    out = {}
    z_all, keep_all = [], []
    for r in rooms:
        v = {"tokens": r["tokens"][None], "R": r["R"][None], "C": r["C"][None], "intr": r["intr"][None],
             "mask": torch.ones(1, len(r["R"]), dtype=torch.bool, device=device)}
        upd, z = run_views(model, v)
        z_all.append(z)
        keep_all.append(keep_loss(upd, v["tokens"], v["mask"]).item())
    z_all = torch.cat(z_all)
    for k in ks:
        z_few, keep_few = [], []
        for r in rooms:
            v = {"tokens": r["tokens"][None, :k], "R": r["R"][None, :k], "C": r["C"][None, :k],
                 "intr": r["intr"][None, :k], "mask": torch.ones(1, k, dtype=torch.bool, device=device)}
            upd, z = run_views(model, v)
            z_few.append(z)
            keep_few.append(keep_loss(upd, v["tokens"], v["mask"]).item())
        sim = torch.cat(z_few) @ z_all.T
        acc = (sim.argmax(1) == torch.arange(len(rooms), device=device)).float().mean().item()
        out[f"k{k}"] = {"top1_room_retrieval": round(acc, 4), "keep_at_k": round(float(np.mean(keep_few)), 5)}
    out["keep_at_100"] = round(float(np.mean(keep_all)), 5)
    out["n_rooms"] = len(rooms)
    return out


def plot_log(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [r["step"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, key, title in zip(ax, ("nce", "keep", "acc"),
                             ("InfoNCE loss", "keep: relative change of 100-view maps", "top-1 positive in batch")):
        a.plot(s, [r[key] for r in rows], color="#2a78d6", lw=1.8)
        a.set_title(title, loc="left", fontsize=11)
        a.set_xlabel("step")
        a.grid(axis="y", color="#e4e3dc")
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="dinov2_fusion")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16, help="rooms per batch (max 16 on an 8 GB GPU)")
    p.add_argument("--kmax_few", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.1, help="InfoNCE temperature")
    p.add_argument("--lam", type=float, default=10.0, help="weight of the keep loss")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(args.model, ckpt=None).to(device)
    out = RESULTS / "training" / model.name
    out.mkdir(parents=True, exist_ok=True)

    train_packs, test_packs = split_packs(complete_packs(PACKS))
    test_ids = {q.name for q in test_packs}
    assert not test_ids & {q.name for q in train_packs}
    ensure_tokens(model, train_packs + test_packs, device)
    ds = RoomDataset(train_packs, model.token_cache,
                     sampler=lambda P, rng: few_and_all(P, rng, args.kmax_few), device=device, labels=False,
                     seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate_rooms)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"train {model.name}: {len(ds)} train rooms, batch {args.batch}, {args.steps} steps, "
          f"{n_par / 1e6:.2f}M trainable parameters", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    rows, t0, step = [], time.time(), 0
    model.train()
    while step < args.steps:
        for batch in loader:
            assert not test_ids & set(batch["video_id"]), "test room in a training batch"
            step += 1
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                _, z_few = run_views(model, batch["few"])
                upd_all, z_all = run_views(model, batch["all"])
                nce, acc = info_nce(z_few, z_all, batch["space_group"], args.tau)
                keep = keep_loss(upd_all, batch["all"]["tokens"], batch["all"]["mask"])
                loss = nce + args.lam * keep
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            rows.append({"step": step, "loss": loss.item(), "nce": nce.item(), "keep": keep.item(),
                         "acc": acc.item(), "lr": sched.get_last_lr()[0]})
            if step % 100 == 0 or step == 1:
                w = rows[-100:]
                print(f"  step {step}/{args.steps}  nce {np.mean([r['nce'] for r in w]):.4f}  "
                      f"keep {np.mean([r['keep'] for r in w]):.5f}  acc {np.mean([r['acc'] for r in w]):.3f}  "
                      f"({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            if step % 500 == 0:   # partial checkpoint, so an interrupted run keeps its progress
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step,
                            "train_videos": [q.name for q in train_packs]}, out / "model_partial.pt")
            if step >= args.steps:
                break
    model.eval()
    torch.save({"model": model.state_dict(), "args": vars(args), "train_videos": [q.name for q in train_packs]},
               out / "model.pt")
    with open(out / "log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    smooth = [{**r, **{k: float(np.mean([q[k] for q in rows[max(0, i - 49):i + 1]])) for k in ("nce", "keep", "acc")}}
              for i, r in enumerate(rows)]
    plot_log(smooth, out / "training_curves.png")

    # report (test rooms used here for the first time, read-only)
    report = {"args": vars(args), "minutes": round((time.time() - t0) / 60, 1),
              "train_rooms": retrieval_report(model, train_packs, device),
              "test_rooms": retrieval_report(model, test_packs, device)}
    (out / "train_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("train_rooms", "test_rooms")}, indent=1))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
