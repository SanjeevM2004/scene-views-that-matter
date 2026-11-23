"""Train the multi-view feature predictor (experiment 1).

  python scripts/train_predictor.py --config configs/exp1.yaml [--set train.steps=200 ...]

Resumes automatically from <out_dir>/last.pt (safe with #SBATCH --requeue).
Validation reports the model loss next to two copy baselines:
  nearest  = predict the feature of the closest context camera
  ctx_mean = predict the mean of the context features
The model must beat `nearest`, otherwise it is not using pose.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.data import FeatureStore, ViewSetDataset, worker_init  # noqa: E402
from mvfp.model import MultiViewPredictor, prediction_loss, target_features  # noqa: E402
from mvfp.utils import append_jsonl, get_device, load_config, seed_everything  # noqa: E402


def pose_distance(a, b):
    """a [B,K,4,4], b [B,T,4,4] -> [B,T,K]: metres + (1 - cos) between forward axes."""
    d_pos = torch.cdist(b[..., :3, 3], a[..., :3, 3])
    cos = torch.einsum("btc,bkc->btk", b[..., :3, 2], a[..., :3, 2])
    return d_pos + (1 - cos)


@torch.no_grad()
def evaluate(model, store, idx, cfg, device):
    model.eval()
    out = {}
    n_views = cfg["data"]["n_views"]
    for k in cfg["train"]["eval_ks"]:
        ds = ViewSetDataset(store, idx, n_views, fixed=True, reps=cfg["train"]["eval_reps"], seed=1234 + k)
        dl = DataLoader(ds, batch_size=256, shuffle=False)
        sums, n = {"model": 0.0, "nearest": 0.0, "ctx_mean": 0.0}, 0
        for b in dl:
            f, p = b["feats"].to(device), b["poses"].to(device)
            cf, cp, tf, tp = f[:, :k], p[:, :k], f[:, k:], p[:, k:]
            pred, _ = model(cf, cp, tp)
            tgt_n = target_features(cf)  # normalized context features
            nn_idx = pose_distance(cp, tp).argmin(-1)                         # [B,T]
            nearest = torch.gather(tgt_n, 1, nn_idx[..., None].expand(-1, -1, tgt_n.shape[-1]))
            mean = tgt_n.mean(1, keepdim=True).expand_as(nearest)
            bs = f.shape[0]
            sums["model"] += prediction_loss(pred, tf).item() * bs
            sums["nearest"] += prediction_loss(nearest, tf).item() * bs
            sums["ctx_mean"] += prediction_loss(mean, tf).item() * bs
            n += bs
        for key, v in sums.items():
            out[f"k{k}/{key}"] = v / n
    model.train()
    return out


def lr_at(step, cfg):
    t = cfg["train"]
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    prog = (step - t["warmup"]) / max(1, t["steps"] - t["warmup"])
    return t["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.steps=200")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    store = FeatureStore(cfg["features_dir"])
    splits = store.splits(cfg["data"]["val_frac"], seed=0)   # split fixed across seeds
    print({k: len(v) for k, v in splits.items()}, flush=True)

    model = MultiViewPredictor(**cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_params/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])

    step, best = 0, float("inf")
    ckpt_path = out / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from step {step}", flush=True)

    ds = ViewSetDataset(store, splits["train"], cfg["data"]["n_views"])
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True,
                    num_workers=cfg["data"]["num_workers"], worker_init_fn=worker_init,
                    persistent_workers=cfg["data"]["num_workers"] > 0)
    rng = np.random.default_rng(cfg["seed"] + step)
    use_amp = cfg["train"]["amp"] and device.type == "cuda"
    k_min, k_max = cfg["data"]["k_min"], cfg["data"]["k_max"]

    t0 = time.time()
    model.train()
    while step < cfg["train"]["steps"]:
        for b in dl:
            if step >= cfg["train"]["steps"]:
                break
            k = int(rng.integers(k_min, k_max + 1))
            f, p = b["feats"].to(device), b["poses"].to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred, _ = model(f[:, :k], p[:, :k], p[:, k:])
            loss = prediction_loss(pred, f[:, k:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            step += 1

            if step % 100 == 0:
                print(f"step {step} k={k} loss {loss.item():.4f} lr {lr_at(step, cfg):.2e} "
                      f"{time.time()-t0:.0f}s", flush=True)
            if step % cfg["train"]["eval_every"] == 0 or step == cfg["train"]["steps"]:
                metrics = evaluate(model, store, splits["val"], cfg, device)
                metrics["step"] = step
                append_jsonl(out / "val_log.jsonl", metrics)
                print("VAL", {k_: round(v, 4) for k_, v in metrics.items()}, flush=True)
                score = metrics[f"k4/model"] if "k4/model" in metrics else list(metrics.values())[0]
                state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                         "best": min(best, score), "cfg": cfg}
                if score < best:
                    best = score
                    torch.save(state, out / "best.pt")
                torch.save(state, ckpt_path)
    print(f"done. best val k4 loss {best:.4f}; {step} steps in {time.time()-t0:.0f}s", flush=True)
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
