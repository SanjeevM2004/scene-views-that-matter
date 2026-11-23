"""Frozen-representation probes for object presence (experiment 1).

Rows (same AttentiveProbe for all):
  --mode raw        tokens = K raw DINOv2 CLS features            [B,K,768]
  --mode student    tokens = z from a trained predictor checkpoint [B,8,384]
  --mode untrained  tokens = z from a randomly initialised encoder [B,8,384]

  python scripts/train_probe.py --config configs/exp1.yaml --mode student \
      --ckpt runs/exp1/seed0/best.pt --out runs/exp1/seed0/probe_student.json

Training uses a fresh random K-view subset per scan per epoch; model selection
uses val mAP; test = the ARKitScenes 'Validation' fold with `eval_reps` fixed
subsets per scan. Reports macro mAP plus seen/unseen AP (was the class visible
in any context view?).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.data import FeatureStore, ViewSetDataset, worker_init  # noqa: E402
from mvfp.metrics import macro_ap, seen_unseen_ap  # noqa: E402
from mvfp.model import AttentiveProbe, MultiViewPredictor  # noqa: E402
from mvfp.utils import get_device, load_config, seed_everything  # noqa: E402


def build_representation(mode, cfg, ckpt, device):
    if mode == "raw":
        return None, cfg["model"]["feat_dim"]
    model = MultiViewPredictor(**cfg["model"]).to(device)
    if mode == "student":
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg["model"]["d"]


@torch.no_grad()
def tokens(encoder, batch, device):
    f, p = batch["feats"].to(device), batch["poses"].to(device)
    return f if encoder is None else encoder.encode_views(f, p)


@torch.no_grad()
def predict(probe, encoder, ds, device):
    probe.eval()
    scores, labels, seen = [], [], []
    for b in DataLoader(ds, batch_size=256, shuffle=False):
        scores.append(torch.sigmoid(probe(tokens(encoder, b, device))).cpu().numpy())
        labels.append(b["presence"].numpy())
        seen.append(b["vis"].any(1).numpy())
    probe.train()
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(seen)


def run_k(k, encoder, in_dim, store, splits, cfg, device, seed):
    pc = cfg["probe"]
    seed_everything(seed)
    probe = AttentiveProbe(in_dim, len(store.classes)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pc["epochs"])
    train_ds = ViewSetDataset(store, splits["train"], k)
    val_ds = ViewSetDataset(store, splits["val"], k, fixed=True, reps=2, seed=99 + k)
    test_ds = ViewSetDataset(store, splits["test"], k, fixed=True, reps=pc["eval_reps"], seed=7 + k)
    dl = DataLoader(train_ds, batch_size=pc["batch_size"], shuffle=True,
                    num_workers=cfg["data"]["num_workers"], worker_init_fn=worker_init)
    best_map, best_state, best_epoch = -1.0, None, -1
    for epoch in range(pc["epochs"]):
        for b in dl:
            logits = probe(tokens(encoder, b, device))
            loss = F.binary_cross_entropy_with_logits(logits, b["presence"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        s, y, _ = predict(probe, encoder, val_ds, device)
        val_map, _ = macro_ap(s, y, pc["min_pos"])
        if val_map > best_map:
            best_map, best_state, best_epoch = val_map, copy.deepcopy(probe.state_dict()), epoch
    probe.load_state_dict(best_state)
    s, y, seen = predict(probe, encoder, test_ds, device)
    test_map, per_class = macro_ap(s, y, pc["min_pos"], store.classes)
    return {"k": k, "val_map": best_map, "best_epoch": best_epoch, "test_map": test_map,
            "per_class_ap": per_class, **seen_unseen_ap(s, y, seen, pc["min_pos"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["raw", "student", "untrained"], required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=None, help="defaults to config seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    if args.mode == "student" and not args.ckpt:
        ap.error("--ckpt is required for --mode student")
    device = get_device(cfg["device"])
    seed_everything(seed)   # also fixes the random init for --mode untrained

    store = FeatureStore(cfg["features_dir"])
    splits = store.splits(cfg["data"]["val_frac"], seed=0)
    encoder, in_dim = build_representation(args.mode, cfg, args.ckpt, device)

    results = {"mode": args.mode, "ckpt": args.ckpt, "seed": seed, "rows": []}
    for k in cfg["probe"]["ks"]:
        r = run_k(k, encoder, in_dim, store, splits, cfg, device, seed)
        print(f"[{args.mode}] K={k:2d} test mAP {r['test_map']:.4f} "
              f"(seen {r['seen']:.4f} / unseen {r['unseen']:.4f})", flush=True)
        results["rows"].append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
