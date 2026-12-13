"""Query probes on frozen scene tokens (experiment 1): WHERE is each object, and WHAT would a new camera see.

--task loc  For every class with exactly one instance in the scan, predict that object's 3D centre in the
            context reference frame (the frame the exp1 encoder already uses: origin = mean context camera
            position, yaw from the first context camera, gravity up). Query = a learned class embedding.
            The error is split into the part ALONG the ray from the nearest context camera that sees the
            object, and the part ACROSS it. "Poses fix the ray, depth fixes the place" predicts a small
            across-ray and a large along-ray error for every row without depth.
--task vis  For 4 held-out views of the scan, predict which of the 17 classes each view sees.
            Query = pose code of the held-out camera in the same frame. Scored by ROC-AUC among the
            classes PRESENT in the scan (room type alone cannot solve it) and by macro AP.

Rows (same probe, same splits and view subsets for every row):
  raw         K raw DINOv2 CLS tokens, no poses
  raw+pose    raw CLS + a learned pose code, trained with the probe
  pose        the pose code alone (camera layout, no image features): the leak control
  untrained   z from a randomly initialised exp1 encoder (gets poses)
  student     z from the trained exp1 encoder (best.pt)

  python scripts/train_query_probe.py --config configs/exp1.yaml --task loc --mode student \
      --ckpt runs/exp1/d768/seed0/best.pt --seed 0 --out runs/exp1/d768/seed0/query_loc_student.json \
      --set model.d=768 model.enc_layers=2 model.mlp_ratio=2
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvfp.data import DeviceViews, FeatureStore  # noqa: E402
from mvfp.model import CrossAttnBlock, PoseEncoder  # noqa: E402
from mvfp.poses import normalize_poses, reference_frame  # noqa: E402
from mvfp.utils import get_device, load_config, seed_everything  # noqa: E402
from train_count_probe import Tokenizer  # noqa: E402
from train_probe import build_representation  # noqa: E402

MODES = ["raw", "raw+pose", "pose", "untrained", "student"]
N_TGT = 4                                   # held-out views per scan for --task vis


class QueryViews(DeviceViews):
    """DeviceViews plus row ids, counts and per-instance boxes on the device."""

    def __init__(self, store, scan_idx, device, counts, boxes):
        super().__init__(store, scan_idx, device)
        idx = np.asarray(scan_idx)
        t = lambda a, dt: torch.from_numpy(np.asarray(a)[idx]).to(self.device, dt)  # noqa: E731
        self.counts = t(counts, torch.long)
        # NB: DeviceViews already uses self.cls for the DINOv2 CLS features; box labels get other names
        self.obj_cls = t(boxes["cls"], torch.long)
        self.obj_cent = t(boxes["cent"], torch.float32)
        self.obj_vis = t(boxes["ivis"], torch.bool)

    def gather(self, rows, views):
        b = super().gather(rows, views)
        b["counts"], b["cls"], b["cent"] = self.counts[rows], self.obj_cls[rows], self.obj_cent[rows]
        b["ivis"] = self.obj_vis[rows[:, None], views]                           # [B, n, M]
        return b


class PoseOnly(nn.Module):
    """Camera layout only: the pose code of each context view, no image features."""

    def __init__(self, dim):
        super().__init__()
        self.pose = PoseEncoder(dim)

    def forward(self, b):
        return self.pose(normalize_poses(b["poses"]))


class QueryProbe(nn.Module):
    """Same for every row: queries cross-attend to the frozen tokens (2 blocks) and are read out."""

    def __init__(self, in_dim, n_out, query, n_classes=17, d=384, heads=6, layers=2):
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(in_dim), nn.Linear(in_dim, d)
        self.q = nn.Embedding(n_classes, d) if query == "class" else PoseEncoder(d)
        self.blocks = nn.ModuleList([CrossAttnBlock(d, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

    def forward(self, tokens, q_in):
        mem = self.proj(self.norm(tokens.float()))
        q = self.q(q_in)
        for blk in self.blocks:
            q = blk(q, mem)
        return self.out(q)


def to_frame(W, x):
    """W [B,4,4] world->reference, x [B,M,3] -> [B,M,3]."""
    return torch.einsum("bij,bmj->bmi", W[:, :3, :3], x) + W[:, None, :3, 3]


def loc_targets(b, k):
    """Query classes, valid mask, targets, and the camera each object is judged from (all in the context frame)."""
    W = reference_frame(b["poses"][:, :k])
    cls, cnt = b["cls"], b["counts"]
    single = cnt.gather(1, cls.clamp_min(0)) == 1
    valid = (cls >= 0) & single
    tgt = to_frame(W, b["cent"])
    cams = to_frame(W, b["poses"][:, :k, :3, 3])                                # [B,k,3]
    d = torch.cdist(tgt, cams)                                                   # [B,M,k]
    sees = b["ivis"][:, :k].transpose(1, 2)                                      # [B,M,k]
    seen = sees.any(-1)
    pick = torch.where(sees, d, d + 1e6).argmin(-1)                              # nearest seeing camera, else nearest
    cam = cams.gather(1, pick[..., None].expand(-1, -1, 3))
    return cls.clamp_min(0), valid, tgt, cam, seen


def split_error(pred, tgt, cam):
    e = pred - tgt
    u = F.normalize(tgt - cam, dim=-1)
    along = (e * u).sum(-1)
    across = (e - along[..., None] * u).norm(dim=-1)
    return e.norm(dim=-1), along.abs(), across


def loc_metrics(rows):
    err, along, across, seen = (np.concatenate([r[i] for r in rows]) for i in range(4))
    out = {"n": int(len(err))}
    for name, m in (("all", np.ones_like(seen)), ("seen", seen), ("unseen", ~seen)):
        if m.sum() == 0:
            continue
        out[name] = {"n": int(m.sum()), "mean_err": float(err[m].mean()), "median_err": float(np.median(err[m])),
                     "acc30": float((err[m] < 0.3).mean()), "acc50": float((err[m] < 0.5).mean()),
                     "along": float(along[m].mean()), "across": float(across[m].mean())}
    return out


def vis_metrics(scores, labels, present):
    s, y, p = (np.concatenate(a) for a in (scores, labels, present))          # [Nq, C] each
    m = p.astype(bool)
    aps = [average_precision_score(y[m[:, c], c], s[m[:, c], c]) for c in range(y.shape[1])
           if m[:, c].sum() > 20 and 0 < y[m[:, c], c].sum() < m[:, c].sum()]
    return {"auc_present": float(roc_auc_score(y[m], s[m])), "map_present": float(np.mean(aps)),
            "n_pairs": int(m.sum()), "pos_rate": float(y[m].mean())}


@torch.no_grad()
def evaluate(task, probe, tok, batches, k):
    probe.eval(); tok.eval()
    rows, sc, lab, pres = [], [], [], []
    for b in batches:
        ctx = {"feats": b["feats"][:, :k], "poses": b["poses"][:, :k]}
        tokens = tok(ctx)
        if task == "loc":
            q, valid, tgt, cam, seen = loc_targets(b, k)
            err, al, ac = split_error(probe(tokens, q).float(), tgt, cam)
            rows.append([x[valid].cpu().numpy() for x in (err, al, ac, seen)])
        else:
            tp = normalize_poses(b["poses"][:, :k], b["poses"][:, k:])[1]
            logit = probe(tokens, tp).float()
            sc.append(logit.reshape(-1, logit.shape[-1]).cpu().numpy())
            lab.append(b["vis"][:, k:].reshape(-1, logit.shape[-1]).cpu().numpy())
            pres.append(b["presence"][:, None].expand(-1, logit.shape[1], -1).reshape(-1, logit.shape[-1]).cpu().numpy())
    probe.train(); tok.train()
    return loc_metrics(rows) if task == "loc" else vis_metrics(sc, lab, pres)


def score(task, m):
    return m["all"]["mean_err"] if task == "loc" else -m["auc_present"]        # lower is better


def run_k(task, k, mode, encoder, in_dim, views, cfg, device, seed):
    pc = cfg["probe"]
    n = k if task == "loc" else k + N_TGT
    seed_everything(seed)
    probe = QueryProbe(in_dim, 3 if task == "loc" else 17, "class" if task == "loc" else "pose").to(device)
    tok = (PoseOnly(cfg["model"]["feat_dim"]) if mode == "pose" else Tokenizer(mode, encoder, cfg)).to(device)
    params = list(probe.parameters()) + [p for p in tok.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=pc["lr"], weight_decay=pc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pc["epochs"])
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + k)
    best, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(pc["epochs"]):
        for b in views["train"].epoch(pc["batch_size"], n, gen):
            tokens = tok({"feats": b["feats"][:, :k], "poses": b["poses"][:, :k]})
            if task == "loc":
                q, valid, tgt, _, _ = loc_targets(b, k)
                if not valid.any():
                    continue
                loss = F.smooth_l1_loss(probe(tokens, q).float()[valid], tgt[valid], beta=0.1)
            else:
                tp = normalize_poses(b["poses"][:, :k], b["poses"][:, k:])[1]
                loss = F.binary_cross_entropy_with_logits(probe(tokens, tp).float(), b["vis"][:, k:].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
        val = score(task, evaluate(task, probe, tok, views["val"].fixed(n, reps=2, seed=99 + k), k))
        if val < best:
            best, best_epoch = val, epoch
            best_state = (copy.deepcopy(probe.state_dict()), copy.deepcopy(tok.state_dict()))
    probe.load_state_dict(best_state[0]); tok.load_state_dict(best_state[1])
    test = evaluate(task, probe, tok, views["test"].fixed(n, reps=pc["eval_reps"], seed=7 + k), k)
    return {"k": k, "best_epoch": best_epoch, "val": best, **test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", choices=["loc", "vis"], required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    if args.mode == "student" and not args.ckpt:
        ap.error("--ckpt is required for --mode student")
    device = get_device(cfg["device"])
    seed_everything(seed)
    store = FeatureStore(cfg["features_dir"])
    root = Path(cfg["features_dir"])
    boxes = dict(np.load(root / "boxes.npz"))
    counts = np.load(root / "counts.npy")
    splits = store.splits(cfg["data"]["val_frac"], seed=0)
    if args.mode in ("raw", "raw+pose", "pose"):
        encoder, in_dim = None, cfg["model"]["feat_dim"]
    else:
        encoder, in_dim = build_representation(args.mode, cfg, args.ckpt, device)
    views = {name: QueryViews(store, idx, device, counts, boxes) for name, idx in splits.items()}
    res = {"task": args.task, "mode": args.mode, "seed": seed, "ckpt": args.ckpt, "rows": []}
    for k in cfg["probe"]["ks"]:
        r = run_k(args.task, k, args.mode, encoder, in_dim, views, cfg, device, seed)
        if args.task == "loc":
            a = r["all"]
            print(f"[loc {args.mode}] K={k:2d} err {a['mean_err']:.3f} m  <30cm {a['acc30']:.3f}  "
                  f"along {a['along']:.3f}  across {a['across']:.3f}  (n {a['n']})", flush=True)
        else:
            print(f"[vis {args.mode}] K={k:2d} AUC(present) {r['auc_present']:.4f}  mAP {r['map_present']:.4f}", flush=True)
        res["rows"].append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
