"""Object-counting probes on frozen representations (experiment 1, counting follow-up).

Same rows, attentive probe, splits and fixed test subsets as train_probe.py (presence), but the
probe predicts how many instances of each of the 17 classes the scan contains (counts.npy).
  --mode mean        no views: predict the training-set mean count per class (floor)
  --mode raw         K raw DINOv2 CLS tokens                           [B,K,768]
  --mode raw2x2      K x 4 raw DINOv2 2x2-pooled patch tokens            [B,4K,768]
  --mode untrained / student / raw+untrained / raw+student   as in train_probe.py (CLS inputs)
Controls for the camera-pose confound (the encoder rows see poses, the raw rows do not):
  --mode raw+pose    raw CLS + a learned pose code (same PoseEncoder and context-normalised poses as
                     the exp1 encoder), trained jointly with the probe on counts. Tests "poses alone".
  --mode supervised  the exp1 encoder architecture (random init), trained end-to-end on counts with
                     the probe, per K (encoder lr = train.lr, probe lr = probe.lr). A reference for
                     "same architecture + poses + direct count labels", not a competitor.

Probe output = log of the expected count per class; loss = Poisson NLL. Model selection on
the val split by MAE on present classes. Test metrics (ARKitScenes Validation fold, eval_reps
fixed view subsets per scan, identical across modes for a given K):
  mae_present   mean |pred - true| over (scan, class) with true >= 1     <- headline
  acc_present   share of those with round(pred) == true
  mae_all       mean |pred - true| over all (scan, class), zeros included
  mae_present_seen / _unseen   present classes visible / not visible in any context view
                               (class-level frustum test; unseen ones cannot be counted from the views)

  python scripts/train_count_probe.py --config configs/exp1.yaml --mode raw --seed 0 \
      --out runs/exp1/d768/seed0/count_raw.json --set model.d=768 model.enc_layers=2 model.mlp_ratio=2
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvfp.data import DeviceViews, FeatureStore  # noqa: E402
from mvfp.model import AttentiveProbe, MultiViewPredictor, PoseEncoder  # noqa: E402
from mvfp.poses import normalize_poses  # noqa: E402
from mvfp.utils import get_device, load_config, seed_everything  # noqa: E402
from torch import nn  # noqa: E402
from train_probe import build_representation  # noqa: E402

MODES = ["mean", "raw", "raw2x2", "untrained", "student", "raw+untrained", "raw+student", "raw+pose", "supervised"]


class CountViews(DeviceViews):
    """DeviceViews plus per-scan counts and (optionally) the 2x2 patch grid."""

    def __init__(self, store, scan_idx, device, counts, grid=None):
        super().__init__(store, scan_idx, device)
        idx = np.asarray(scan_idx)
        self.counts = torch.from_numpy(counts[idx].astype(np.float32)).to(self.device)
        self.grid = None if grid is None else torch.from_numpy(np.asarray(grid[idx], dtype=np.float16)).to(self.device)

    def gather(self, rows, views):
        b = super().gather(rows, views)
        b["counts"] = self.counts[rows]
        if self.grid is not None:
            b["grid"] = self.grid[rows[:, None], views].float()                     # [B,n,4,D]
        return b


class Tokenizer(nn.Module):
    """Batch -> probe tokens. Trainable only for raw+pose and supervised; frozen encoders stay frozen."""

    def __init__(self, mode, frozen_encoder, cfg):
        super().__init__()
        self.mode = mode
        self.__dict__["frozen"] = frozen_encoder          # not a submodule: never trained or copied
        if mode == "raw+pose":
            self.pose = PoseEncoder(cfg["model"]["feat_dim"])
        if mode == "supervised":
            self.enc = MultiViewPredictor(**cfg["model"])

    def forward(self, b):
        if self.mode == "raw2x2":
            g = b["grid"]
            return g.reshape(g.shape[0], -1, g.shape[-1])
        f, p = b["feats"], b["poses"]
        if self.mode in ("raw", "mean"):
            return f
        if self.mode == "raw+pose":
            return f + self.pose(normalize_poses(p))
        if self.mode == "supervised":
            return self.enc.encode_views(f, p)
        with torch.no_grad():
            z = self.frozen.encode_views(f, p)
        return torch.cat([f, z], 1) if self.frozen.with_raw else z


def count_metrics(pred, true, seen):
    """pred, true [M,C] counts; seen [M,C] bool (class visible in a context view)."""
    present = true >= 1
    err = np.abs(pred - true)
    out = {"mae_all": float(err.mean()), "mae_present": float(err[present].mean()),
           "acc_present": float((np.rint(pred[present]) == true[present]).mean()),
           "n_present": int(present.sum())}
    for name, m in (("seen", present & seen), ("unseen", present & ~seen)):
        out[f"mae_present_{name}"] = float(err[m].mean()) if m.any() else float("nan")
        out[f"n_present_{name}"] = int(m.sum())
    return out


@torch.no_grad()
def predict(mode, probe, tok, batches, mean_rate=None):
    preds, trues, seens = [], [], []
    for m in (probe, tok):
        if m is not None:
            m.eval()
    for b in batches:
        if mode == "mean":
            p = mean_rate.expand_as(b["counts"])
        else:
            p = torch.exp(probe(tok(b)).float())
        preds.append(p.cpu().numpy())
        trues.append(b["counts"].cpu().numpy())
        seens.append(b["vis"].any(1).cpu().numpy())
    for m in (probe, tok):
        if m is not None:
            m.train()
    return np.concatenate(preds), np.concatenate(trues), np.concatenate(seens)


def run_k(k, mode, encoder, in_dim, n_classes, views, cfg, device, seed):
    pc = cfg["probe"]
    test_batches = lambda: views["test"].fixed(k, reps=pc["eval_reps"], seed=7 + k)  # noqa: E731 (same as presence)
    if mode == "mean":
        mean_rate = views["train"].counts.mean(0, keepdim=True)
        return {"k": k, **count_metrics(*predict(mode, None, None, test_batches(), mean_rate))}
    seed_everything(seed)
    probe = AttentiveProbe(in_dim, n_classes).to(device)
    tok = Tokenizer(mode, encoder, cfg).to(device)
    groups = [{"params": list(probe.parameters()), "lr": pc["lr"]}]
    tok_params = [p for p in tok.parameters() if p.requires_grad]
    if tok_params:
        groups.append({"params": tok_params, "lr": cfg["train"]["lr"] if mode == "supervised" else pc["lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=pc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pc["epochs"])
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + k)
    best, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(pc["epochs"]):
        for b in views["train"].epoch(pc["batch_size"], k, gen):
            loss = F.poisson_nll_loss(probe(tok(b)), b["counts"], log_input=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tok_params:
                torch.nn.utils.clip_grad_norm_(tok_params, 1.0)
            opt.step()
        sched.step()
        val = count_metrics(*predict(mode, probe, tok, views["val"].fixed(k, reps=2, seed=99 + k)))["mae_present"]
        if val < best:
            best, best_epoch = val, epoch
            best_state = (copy.deepcopy(probe.state_dict()), copy.deepcopy(tok.state_dict()))
    probe.load_state_dict(best_state[0])
    tok.load_state_dict(best_state[1])
    return {"k": k, "val_mae_present": best, "best_epoch": best_epoch,
            "n_trainable_tokenizer": sum(p.numel() for p in tok_params),
            **count_metrics(*predict(mode, probe, tok, test_batches()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    if args.mode.endswith("student") and not args.ckpt:
        ap.error("--ckpt is required for --mode student")
    device = get_device(cfg["device"])
    seed_everything(seed)

    store = FeatureStore(cfg["features_dir"])
    root = Path(cfg["features_dir"])
    counts = np.load(root / "counts.npy")
    grid = np.load(root / "patch2x2.npy", mmap_mode="r") if args.mode == "raw2x2" else None
    splits = store.splits(cfg["data"]["val_frac"], seed=0)
    if args.mode in ("mean", "raw", "raw2x2", "raw+pose"):
        encoder, in_dim = None, cfg["model"]["feat_dim"]
    elif args.mode == "supervised":
        encoder, in_dim = None, cfg["model"]["d"]
    else:
        encoder, in_dim = build_representation(args.mode, cfg, args.ckpt, device)
    views = {name: CountViews(store, idx, device, counts, grid) for name, idx in splits.items()}

    results = {"mode": args.mode, "ckpt": args.ckpt, "seed": seed, "task": "count", "rows": []}
    for k in cfg["probe"]["ks"]:
        r = run_k(k, args.mode, encoder, in_dim, len(store.classes), views, cfg, device, seed)
        print(f"[{args.mode}] K={k:2d} MAE present {r['mae_present']:.3f} (seen {r['mae_present_seen']:.3f} / "
              f"unseen {r['mae_present_unseen']:.3f}), exact {r['acc_present']:.3f}, MAE all {r['mae_all']:.3f}",
              flush=True)
        results["rows"].append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
