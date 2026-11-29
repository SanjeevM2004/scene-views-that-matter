"""Exp1b step 2: is there a gap? Raw-view novel-view depth probe vs K (CPU or GPU).

Rows (same probe architecture, mvfp/probe3d.py):
  prior : no context, per-cell mean log depth of the training targets (per grid shape)
  rays  : context = ray embeddings of K context cells only (where the cameras look)
  raw   : context = frozen DINOv2 cell features + ray embeddings of K context views
Training (Training fold): each step draws random K from --train-ks, K context views and
--n-tgt target views at random out of the 32. Loss: L1 on log depth of valid target cells.
Evaluation (Validation fold): the fixed targets and context subsets saved by exp1b_coverage.py,
scored separately on cells the context saw / did not see (labels from that file).

  python scripts/exp1b_probe.py --features data/exp1b/features --coverage data/exp1b/coverage.npz \
      --manifest data/exp1b/pilot.jsonl --out data/exp1b/probe_raw.json --mode raw
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.probe3d import RayDepthProbe  # noqa: E402


def load(args):
    meta = json.loads((args.features / "meta.json").read_text())
    cov = np.load(args.coverage, allow_pickle=False)
    recs = {json.loads(l)["video_id"]: json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()}
    fidx = {v: i for i, v in enumerate(meta["video_ids"])}
    vids = [str(v) for v in cov["video_ids"]]
    order = np.array([fidx[v] for v in vids])
    feats = np.load(args.features / "patches.npy", mmap_mode="r")
    data = {
        "vids": vids, "folds": np.array([str(f) for f in cov["folds"]]),
        "feats": torch.from_numpy(np.asarray(feats[order])),                         # fp16 [N,V,48,F]
        "rays": torch.from_numpy(np.load(args.features / "rays.npy")[order]),        # [N,V,48,6]
        "poses": torch.tensor(np.array([recs[v]["poses"] for v in vids]), dtype=torch.float32),
        "depth": torch.from_numpy(cov["cell_depth"].astype(np.float32)),             # [N,V,48], NaN invalid
        "grid": [tuple(g) for g in cov["grid"]], "ks": [int(k) for k in cov["ks"]],
        "targets": torch.from_numpy(cov["targets"].astype(np.int64)),                 # [N,T]
        "subsets": torch.from_numpy(cov["subsets"].astype(np.int64)),                 # [N,nK,reps,maxK]
        "cells": torch.from_numpy(cov["cells"].astype(np.int64)),                     # [N,nK,reps,T,48]
    }
    assert np.allclose(np.array([g for g in meta["grids"]])[order], np.array(data["grid"])), "grid mismatch"
    return data


def gather(data, rows, views):
    """rows [B], views [B,n] -> rays [B,n,48,6], feats, depth [B,n,48]."""
    r = rows[:, None]
    return data["rays"][r, views], data["feats"][r, views], data["depth"][r, views]


def metrics(pred_log, depth, labels):
    """pred_log, depth [M]; labels [M] (1 unseen, 0 seen, -1 unlabelled) -> dict of sums."""
    ok = torch.isfinite(depth) & (depth > 0)
    out = {}
    for name, m in (("all", ok), ("seen", ok & (labels == 0)), ("unseen", ok & (labels == 1))):
        p, d = pred_log[m].exp(), depth[m]
        out[name] = {"n": int(m.sum()), "absrel": float((p - d).abs().div(d).sum()),
                     "d1": float((torch.maximum(p / d, d / p) < 1.25).sum()),
                     "l1log": float((p.log() - d.log()).abs().sum())}
    return out


def merge(acc, m):
    for k, v in m.items():
        a = acc.setdefault(k, {"n": 0, "absrel": 0.0, "d1": 0.0, "l1log": 0.0})
        for kk in a:
            a[kk] += v[kk]


def finish(acc):
    return {k: {"n": v["n"], "absrel": v["absrel"] / max(v["n"], 1), "d1": v["d1"] / max(v["n"], 1),
                "l1log": v["l1log"] / max(v["n"], 1)} for k, v in acc.items()}


def prior_table(data, train_rows):
    """Per (grid shape, cell) mean log depth over all training views."""
    table = {}
    for g in set(data["grid"]):
        rows = [i for i in train_rows if data["grid"][i] == g]
        d = data["depth"][rows].reshape(-1, 48)
        ld = torch.where(torch.isfinite(d) & (d > 0), d.clamp_min(1e-3).log(), torch.nan)
        table[g] = torch.nanmean(ld, 0)
    return table


@torch.no_grad()
def evaluate(model, data, rows, args, device, prior=None):
    res = {}
    for ki, k in enumerate(data["ks"]):
        acc = {}
        for r in range(data["subsets"].shape[2]):
            for i in range(0, len(rows), args.batch):
                b = torch.tensor(rows[i:i + args.batch])
                ctx = data["subsets"][b, ki, r, :k]
                tgt = data["targets"][b]
                labels = data["cells"][b, ki, r]                              # [B,T,48]
                tr, _, td = gather(data, b, tgt)
                if prior is not None:
                    pred = torch.stack([prior[data["grid"][int(j)]] for j in b])[:, None].expand_as(td)
                else:
                    cr, cf, _ = gather(data, b, ctx)
                    ref = data["poses"][b, ctx[:, 0]]
                    pred = model(cr.to(device), tr.to(device), cf.to(device) if args.mode == "raw" else None,
                                 ref.to(device)).cpu()
                merge(acc, metrics(pred.reshape(-1), td.reshape(-1), labels.reshape(-1)))
        res[k] = finish(acc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/exp1b/features"))
    ap.add_argument("--coverage", type=Path, default=Path("data/exp1b/coverage.npz"))
    ap.add_argument("--manifest", type=Path, default=Path("data/exp1b/pilot.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["raw", "rays", "prior"], default="raw")
    ap.add_argument("--train-ks", type=int, nargs="+", default=[2, 4, 8, 16, 24])
    ap.add_argument("--n-tgt", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load(args)
    train_rows = [i for i, f in enumerate(data["folds"]) if f == "Training"]
    test_rows = [i for i, f in enumerate(data["folds"]) if f == "Validation"]
    print(f"{len(train_rows)} train scans, {len(test_rows)} test scans, mode {args.mode}, device {device}", flush=True)
    t0 = time.time()

    if args.mode == "prior":
        res = evaluate(None, data, test_rows, args, device, prior=prior_table(data, train_rows))
        n_params = 0
    else:
        model = RayDepthProbe(data["feats"].shape[-1], args.d, layers=args.layers,
                              use_feats=args.mode == "raw").to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
        g = torch.Generator().manual_seed(args.seed)
        n_views = data["rays"].shape[1]
        for step in range(1, args.steps + 1):
            k = args.train_ks[int(torch.randint(len(args.train_ks), (1,), generator=g))]
            b = torch.tensor(train_rows)[torch.randint(len(train_rows), (args.batch,), generator=g)]
            perm = torch.rand(args.batch, n_views, generator=g).argsort(1)
            ctx, tgt = perm[:, :k], perm[:, k:k + args.n_tgt]
            cr, cf, _ = gather(data, b, ctx)
            tr, _, td = gather(data, b, tgt)
            ref = data["poses"][b, ctx[:, 0]]
            pred = model(cr.to(device), tr.to(device), cf.to(device) if args.mode == "raw" else None, ref.to(device))
            td = td.to(device)
            ok = torch.isfinite(td) & (td > 0)
            loss = (pred[ok] - td[ok].log()).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0 or step == 1:
                print(f"step {step} k={k} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        model.eval()
        res = evaluate(model, data, test_rows, args, device)

    out = {"mode": args.mode, "n_params": n_params, "args": {k: str(v) for k, v in vars(args).items()},
           "results": {str(k): v for k, v in res.items()}, "time_s": round(time.time() - t0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\n{args.mode}: AbsRel (lower is better) / delta<1.25 on Validation targets")
    print(f"{'K':>3s}  {'all':>13s}  {'seen':>13s}  {'unseen':>13s}  unseen share")
    for k, r in res.items():
        cols = "  ".join(f"{r[s]['absrel']:.3f} / {r[s]['d1']:.2f}" for s in ("all", "seen", "unseen"))
        print(f"{k:3d}  {cols}  {r['unseen']['n'] / max(r['seen']['n'] + r['unseen']['n'], 1):.2f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
