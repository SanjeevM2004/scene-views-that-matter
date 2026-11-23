"""Frozen-representation probes for object presence (experiment 1).

Rows (same AttentiveProbe for all):
  --mode raw        tokens = K raw DINOv2 CLS features            [B,K,768]
  --mode student    tokens = z from a trained predictor checkpoint [B,8,384]
  --mode untrained  tokens = z from a randomly initialised encoder [B,8,384]
  --mode raw+student / raw+untrained
                    tokens = [K raw CLS ; z] concatenated along the token axis
                    [B,K+8,768] (needs model.d == 768). The fair test of whether
                    z adds information on top of the raw views; raw+untrained
                    controls for the extra tokens/capacity.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.data import DeviceViews, FeatureStore  # noqa: E402
from mvfp.metrics import macro_ap, seen_unseen_ap  # noqa: E402
from mvfp.model import AttentiveProbe, MultiViewPredictor  # noqa: E402
from mvfp.utils import get_device, load_config, seed_everything  # noqa: E402


def build_representation(mode, cfg, ckpt, device):
    if mode == "raw":
        return None, cfg["model"]["feat_dim"]
    with_raw = mode.startswith("raw+")
    if with_raw and cfg["model"]["d"] != cfg["model"]["feat_dim"]:
        raise SystemExit(f"--mode {mode} concatenates raw tokens with z: needs model.d == feat_dim")
    model = MultiViewPredictor(**cfg["model"]).to(device)
    model.with_raw = with_raw
    if mode.endswith("student"):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg["model"]["d"]


@torch.no_grad()
def tokens(encoder, batch):
    f, p = batch["feats"], batch["poses"]
    if encoder is None:
        return f
    z = encoder.encode_views(f, p)
    return torch.cat([f, z], dim=1) if encoder.with_raw else z


@torch.no_grad()
def predict(probe, encoder, batches):
    probe.eval()
    scores, labels, seen = [], [], []
    for b in batches:
        scores.append(torch.sigmoid(probe(tokens(encoder, b))).float().cpu().numpy())
        labels.append(b["presence"].cpu().numpy())
        seen.append(b["vis"].any(1).cpu().numpy())
    probe.train()
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(seen)


def run_k(k, encoder, in_dim, store, views, cfg, device, seed):
    pc = cfg["probe"]
    seed_everything(seed)
    probe = AttentiveProbe(in_dim, len(store.classes)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pc["epochs"])
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + k)
    best_map, best_state, best_epoch = -1.0, None, -1
    for epoch in range(pc["epochs"]):
        for b in views["train"].epoch(pc["batch_size"], k, gen):
            logits = probe(tokens(encoder, b))
            loss = F.binary_cross_entropy_with_logits(logits, b["presence"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        s, y, _ = predict(probe, encoder, views["val"].fixed(k, reps=2, seed=99 + k))
        val_map, _ = macro_ap(s, y, pc["min_pos"])
        if val_map > best_map:
            best_map, best_state, best_epoch = val_map, copy.deepcopy(probe.state_dict()), epoch
    probe.load_state_dict(best_state)
    s, y, seen = predict(probe, encoder, views["test"].fixed(k, reps=pc["eval_reps"], seed=7 + k))
    test_map, per_class = macro_ap(s, y, pc["min_pos"], store.classes)
    return {"k": k, "val_map": best_map, "best_epoch": best_epoch, "test_map": test_map,
            "per_class_ap": per_class, **seen_unseen_ap(s, y, seen, pc["min_pos"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["raw", "student", "untrained", "raw+student", "raw+untrained"],
                    required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=None, help="defaults to config seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    if args.mode.endswith("student") and not args.ckpt:
        ap.error("--ckpt is required for --mode student")
    device = get_device(cfg["device"])
    seed_everything(seed)   # also fixes the random init for --mode untrained

    store = FeatureStore(cfg["features_dir"])
    splits = store.splits(cfg["data"]["val_frac"], seed=0)
    encoder, in_dim = build_representation(args.mode, cfg, args.ckpt, device)
    views = {name: DeviceViews(store, idx, device) for name, idx in splits.items()}

    results = {"mode": args.mode, "ckpt": args.ckpt, "seed": seed, "rows": []}
    for k in cfg["probe"]["ks"]:
        r = run_k(k, encoder, in_dim, store, views, cfg, device, seed)
        print(f"[{args.mode}] K={k:2d} test mAP {r['test_map']:.4f} "
              f"(seen {r['seen']:.4f} / unseen {r['unseen']:.4f})", flush=True)
        results["rows"].append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
