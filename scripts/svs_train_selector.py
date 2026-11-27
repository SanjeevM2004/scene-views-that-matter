"""Train the student selector on teacher labels.

  mode=set  : regress teacher log p(correct | S) for every labelled subset (MSE + within-question
              listwise ranking). Selection = greedy forward with the learned set function.
  mode=point: regress per-view teacher datamodel weights (ablation: per-view selector).

  python scripts/svs_train_selector.py --mode set --teacher data/svs/teacher --siglip data/svs/siglip \
      --questions data/svs/questions.jsonl --out runs/svs/set_seed0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.utils import seed_everything  # noqa: E402
from svs.data import SiglipStore, load_questions, load_teacher, manifest_poses  # noqa: E402
from svs.model import SetValueNet, fit_datamodel, pose_codes  # noqa: E402

LOGP_MIN = -6.0


class Batches:
    """Teacher-labelled questions of one split, as tensors on device."""

    def __init__(self, qs, teacher, store, poses, device, use_grid=True):
        qs = [q for q in qs if q["qid"] in teacher]
        self.qs = qs
        scans = sorted({q["scan"] for q in qs})
        row = {s: i for i, s in enumerate(scans)}
        self.scan_row = torch.tensor([row[q["scan"]] for q in qs], device=device)
        self.img = torch.from_numpy(np.stack([store.img[s] for s in scans]).astype(np.float32)).to(device)
        self.grid = torch.from_numpy(np.stack([store.grid[s] for s in scans]).astype(np.float32)).to(device) \
            if use_grid and store.grid is not None else None
        P = torch.from_numpy(np.stack([poses[s] for s in scans])).to(device)
        self.pose = pose_codes(P).float()
        self.txt = torch.from_numpy(np.stack([store.text(q["qid"]) for q in qs]).astype(np.float32)).to(device)
        V = self.img.shape[1]
        M = min(len(teacher[q["qid"]]["subsets"]) for q in qs) + 1      # + full set
        mem = torch.zeros(len(qs), M, V, dtype=torch.bool)
        y = torch.zeros(len(qs), M)
        w = torch.zeros(len(qs), V)
        for i, q in enumerate(qs):
            t = teacher[q["qid"]]
            subs, lp = t["subsets"][: M - 1] + [list(range(V))], t["logp"][: M - 1] + [t["full_logp"]]
            for m, s in enumerate(subs):
                mem[i, m, s] = True
            y[i] = torch.tensor(np.maximum(lp, LOGP_MIN))
            _, wi = fit_datamodel(t["subsets"], np.maximum(t["logp"], LOGP_MIN), V)
            w[i] = torch.from_numpy((wi - wi.mean()) / (wi.std() + 1e-6))
        self.mem, self.y, self.w = mem.to(device), y.to(device), w.to(device)
        self.n, self.M, self.V = len(qs), M, V

    def views(self, net, idx):
        r = self.scan_row[idx]
        return net.encode_views(self.img[r], None if self.grid is None else self.grid[r], self.pose[r])


def loss_fn(net, data, idx, mode, tau=0.5, lam=1.0):
    v = data.views(net, idx)                                   # [Q,V,d]
    t = data.txt[idx]
    if mode == "set":
        Q, M = len(idx), data.M
        pred = net(v.repeat_interleave(M, 0), t.repeat_interleave(M, 0), data.mem[idx].flatten(0, 1)).view(Q, M)
        y = data.y[idx]
        rank = -(F.softmax(y / tau, -1) * F.log_softmax(pred / tau, -1)).sum(-1).mean()
        return F.mse_loss(pred, y) + lam * rank, pred, y
    pred = net(v, t)
    y = data.w[idx]
    rank = -(F.softmax(y / tau, -1) * F.log_softmax(pred / tau, -1)).sum(-1).mean()
    return F.mse_loss(pred, y) + lam * rank, pred, y


@torch.no_grad()
def evaluate(net, data, mode, bs=64):
    net.eval()
    rhos, losses = [], []
    for b in range(0, data.n, bs):
        idx = torch.arange(b, min(b + bs, data.n), device=data.y.device)
        loss, pred, y = loss_fn(net, data, idx, mode)
        losses.append(float(loss) * len(idx))
        for p, t in zip(pred.cpu().numpy(), y.cpu().numpy()):
            if np.std(t) > 1e-6:
                rhos.append(spearmanr(p, t).statistic)
    net.train()
    return sum(losses) / data.n, float(np.nanmean(rhos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["set", "point"], default="set")
    ap.add_argument("--teacher", nargs="+", default=["data/svs/teacher"])
    ap.add_argument("--siglip", default="data/svs/siglip")
    ap.add_argument("--questions", nargs="+", default=["data/svs/questions.jsonl"])
    ap.add_argument("--manifest", default="data/arkit_manifest.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32, help="questions per step (x M subsets in set mode)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = load_teacher(args.teacher)
    store = SiglipStore(args.siglip)
    poses = manifest_poses(args.manifest)
    tr = Batches(load_questions(args.questions, splits=["train"]), teacher, store, poses, dev, not args.no_grid)
    va = Batches(load_questions(args.questions, splits=["val"]), teacher, store, poses, dev, not args.no_grid)
    print(f"train {tr.n} questions, val {va.n}; M={tr.M} subsets each", flush=True)

    cfg = dict(d_img=store.img.shape[-1], d_txt=store.txt.shape[-1], d=args.d, layers=args.layers,
               n_grid=0 if args.no_grid else 4, mode=args.mode)
    net = SetValueNet(**cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps))))
    args.out.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, tr.n, (args.bs,), generator=g).to(dev)
        loss, _, _ = loss_fn(net, tr, idx, args.mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            vl, rho = evaluate(net, va, args.mode)
            print(f"step {step} train {float(loss):.4f} | val loss {vl:.4f} within-question spearman {rho:.3f}",
                  flush=True)
            with open(args.out / "val_log.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "val_loss": vl, "val_spearman": rho}) + "\n")
            if rho > best:
                best = rho
                torch.save({"cfg": cfg, "state": net.state_dict(), "step": step, "val_spearman": rho},
                           args.out / "best.pt")
    print(f"best val spearman {best:.3f}; saved {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
