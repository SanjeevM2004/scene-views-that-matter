#!/usr/bin/env python3
"""Computational efficiency and "what gets highlighted": ours (dinov2_depth_ae) vs VGGT-style vs VGGT-1B.

Part 1, efficiency (numbers saved to JSON, figure regenerated from it with --plot_only):
  parameters (trainable / frozen), and for k = 1..100 views: wall time and peak GPU memory of
    encoder   frozen DINOv2-S per view (shared by ours and VGGT-style; measured once per image)
    mixing    the cross-view part: ours = 128 memory latents read all k*G patches (linear in k);
              VGGT-style = global attention over all k*G patches (quadratic in k)
    query     reading 20k 3D points (projection + depth weights + memory query)
  VGGT-1B (its own ViT-L encoder + 24 frame/global blocks, 518 px, bf16) for k <= 20 (8 GB GPU).
  Analytic attention FLOPs of the cross-view mixing for all three.
Part 2, attention maps on one test room (images + poses only; sensor depth shown for comparison only):
  ours  memory read attention (where the 128 latents look), depth-based view weights w_v at an object,
        predicted depth (frozen teacher decoder of the distilled embedding)
  VGGT-style  global attention of the object's patch over all patches of all views (last block)

  python analysis/efficiency_attention.py              # measure + plot
  python analysis/efficiency_attention.py --plot_only  # replot from the saved JSON
Outputs: analysis/results/performance/ efficiency.png/.pdf, efficiency.json, attention_maps.png/.pdf
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.paths import PACKS, PROJECT_ROOT  # noqa: E402
from utils.room import Room  # noqa: E402

OUT = PROJECT_ROOT / "analysis" / "results" / "performance"
KS = [1, 2, 5, 10, 20, 50, 100]
KS_VGGT = [1, 2, 5, 10, 20]
ROOM = "42898521"
G = 14 * 18
COL = {"ours": "#0e8a5f", "vggtmini": "#e8a33d", "vggt": "#d64545"}
LAB = {"ours": "Ours: depth-AE distilled, depth-aggregated", "vggtmini": "VGGT-style (alternating attention), trained",
       "vggt": "VGGT-1B, pretrained"}


def sync_time(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def peak_mem(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def n_params(m, trainable_only=True):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def measure(room) -> dict:
    res = {"ks": KS, "ks_vggt": KS_VGGT}
    X = room.X[torch.randperm(len(room.X), device=room.X.device)[:20000]]    # 20k real query points
    for key, name in (("ours", "dinov2_depth_ae"), ("vggtmini", "dinov2_vggtmini")):
        m = get_model(name).cuda().eval()
        frozen = [p for n, p in m.named_parameters() if n.startswith("tdec")]
        res[f"{key}_params"] = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in frozen)
        mix_t, mix_m, tot_t, tot_m = [], [], [], []
        for k in KS:
            S = np.arange(k) % room.P
            v = room.views(S)
            args = (v.tokens[None], v.R[None], v.C[None], v.intr[None], torch.ones(1, k, dtype=torch.bool, device="cuda"))
            mix_t.append(sync_time(lambda: m.scene(*args)))
            mix_m.append(peak_mem(lambda: m.scene(*args)))
            full = lambda: m(v)["query"](X)
            tot_t.append(sync_time(full, reps=3))
            tot_m.append(peak_mem(full))
            print(f"  {key} k={k}: mixing {mix_t[-1] * 1e3:.1f} ms {mix_m[-1]:.0f} MB | forward+query "
                  f"{tot_t[-1] * 1e3:.1f} ms {tot_m[-1]:.0f} MB", flush=True)
        res |= {f"{key}_mix_ms": [t * 1e3 for t in mix_t], f"{key}_mix_mb": mix_m,
                f"{key}_fwd_ms": [t * 1e3 for t in tot_t], f"{key}_fwd_mb": tot_m}
        del m
        torch.cuda.empty_cache()
    # frozen DINOv2-S encoder, per image (both of our-data models use it)
    enc = get_model("dinov2").cuda().eval()
    imgs = torch.rand(10, 3, 192, 256, device="cuda")
    res["dinov2_ms_per_view"] = sync_time(lambda: enc.encode(imgs)) * 1e3 / 10
    res["dinov2_params"] = sum(p.numel() for p in enc.backbone("cuda").parameters())
    del enc
    torch.cuda.empty_cache()
    # VGGT-1B
    try:
        from eval.sota_vggt import load_vggt
        vg = load_vggt()
        res["vggt_params"] = sum(p.numel() for p in vg.parameters())
        vt, vm = [], []
        for k in KS_VGGT:
            x = torch.rand(1, k, 3, 392, 518, device="cuda")

            def run():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vg(x)
            vt.append(sync_time(run, reps=3) * 1e3)
            vm.append(peak_mem(run))
            print(f"  vggt k={k}: {vt[-1]:.0f} ms {vm[-1]:.0f} MB", flush=True)
        res |= {"vggt_fwd_ms": vt, "vggt_fwd_mb": vm}
        del vg
    except Exception as e:                                            # never lose the other numbers
        print(f"  VGGT-1B timing skipped: {e}", flush=True)
    torch.cuda.empty_cache()
    return res


def attn_flops(k, kind, w=256, M=128):
    """Cross-view attention FLOPs (QK^T + AV, all heads): ours = latent read + latent write-back, linear in k;
    VGGT-style = 3 global blocks over k*G tokens; VGGT-1B = 24 global blocks, width 1024, 37x28 patches + 5 tokens."""
    N = float(k) * G
    if kind == "ours":
        return 2 * (2 * M * N * w)                                   # read (M <- N) + write (N <- M)
    if kind == "vggtmini":
        return 3 * 2 * N * N * w
    Nv = float(k) * (37 * 28 + 5)
    return 24 * 2 * Nv * Nv * 1024


def plot_efficiency(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    ks, kv = np.array(res["ks"]), np.array(res["ks_vggt"])
    enc = res["dinov2_ms_per_view"]
    # (a) parameters
    a = ax[0]
    names = ["ours", "vggtmini", "vggt"]
    tr = [res["ours_params"] / 1e6, res["vggtmini_params"] / 1e6, res.get("vggt_params", np.nan) / 1e6]
    fz = [res["dinov2_params"] / 1e6, res["dinov2_params"] / 1e6, 0]
    y = np.arange(3)
    a.barh(y + 0.18, tr, height=0.34, left=0.1, color=[COL[n] for n in names], label="trained (ours, VGGT-style) / all (VGGT-1B)")
    a.barh(y[:2] - 0.18, fz[:2], height=0.34, left=0.1, color="#c9c7bd", label="frozen DINOv2-S encoder (shared)")
    for i, (t, f) in enumerate(zip(tr, fz)):
        a.text(t * 1.15, i + 0.18, f"{t:.1f}M", va="center", fontsize=9)
        if f:
            a.text(f * 1.15, i - 0.18, f"{f:.0f}M frozen", va="center", fontsize=8.5, color="#666")
    a.set_yticks(y, ["Ours", "VGGT-style", "VGGT-1B"])
    a.set_xscale("log")
    a.set_xlim(0.1, 8000)
    a.set_xlabel("parameters (millions, log)")
    a.set_title("(a) Model size", loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.72))
    # (b) cross-view mixing FLOPs
    a = ax[1]
    kk = [1, 2, 5, 10, 20, 50, 100]
    for n in names:
        a.plot(kk, [attn_flops(k, n) / 1e9 for k in kk], color=COL[n], lw=2.2, marker="o", ms=4, label=LAB[n])
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("views k (log)"); a.set_ylabel("GFLOPs (log)")
    a.set_title("(b) Cross-view attention cost: O(k) vs O(k^2)", loc="left")
    a.text(0.03, 0.97, "slope 1 = linear (ours), slope 2 = quadratic", transform=a.transAxes, va="top", fontsize=8.5, color="#555")
    # (c) wall time: encoder + mixing + query
    a = ax[2]
    a.plot(ks, np.array(res["ours_fwd_ms"]) + enc * ks, color=COL["ours"], lw=2.2, marker="o", ms=4, label=LAB["ours"])
    a.plot(ks, np.array(res["vggtmini_fwd_ms"]) + enc * ks, color=COL["vggtmini"], lw=2.2, marker="o", ms=4, label=LAB["vggtmini"])
    a.plot(ks, np.array(res["ours_mix_ms"]), color=COL["ours"], lw=1.4, ls=":", label="ours: cross-view mixing only")
    a.plot(ks, np.array(res["vggtmini_mix_ms"]), color=COL["vggtmini"], lw=1.4, ls=":", label="VGGT-style: cross-view mixing only")
    if "vggt_fwd_ms" in res:
        a.plot(kv, res["vggt_fwd_ms"], color=COL["vggt"], lw=2.2, marker="o", ms=4, label=LAB["vggt"] + " (k <= 20 on 8 GB)")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("views k (log)"); a.set_ylabel("ms per room (log)")
    a.set_title("(c) Wall time (RTX 4060, incl. image encoder)", loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="upper left")
    # (d) peak memory
    a = ax[3]
    a.plot(ks, res["ours_fwd_mb"], color=COL["ours"], lw=2.2, marker="o", ms=4, label=LAB["ours"])
    a.plot(ks, res["vggtmini_fwd_mb"], color=COL["vggtmini"], lw=2.2, marker="o", ms=4, label=LAB["vggtmini"])
    if "vggt_fwd_mb" in res:
        a.plot(kv, res["vggt_fwd_mb"], color=COL["vggt"], lw=2.2, marker="o", ms=4, label=LAB["vggt"])
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("views k (log)"); a.set_ylabel("peak extra GPU memory, MB (log)")
    a.set_title("(d) Peak GPU memory", loc="left")
    for a in ax[1:]:
        a.grid(color="#e4e3dc", lw=0.6)
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Computational efficiency: ours vs. VGGT (same 20 test rooms, same GPU)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"efficiency.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- attention maps
def attn_weights(attn_mod, q, kv):
    """Softmax attention weights of a models.fusion.Attention for inputs (already layer-normed): (h, Nq, Nk)."""
    B, Nq, w = q.shape
    h = attn_mod.h
    Q = attn_mod.q(q).view(B, Nq, h, w // h).transpose(1, 2)
    K = attn_mod.kv(kv)[..., :w].view(B, -1, h, w // h).transpose(1, 2)
    return torch.softmax(Q @ K.transpose(-1, -2) / math.sqrt(w // h), -1)[0]


@torch.no_grad()
def attention_figure(room, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from eval.object_probe import room_object_list
    from eval.ladder import CLASSES
    from utils.depth import BINS, depth_hist
    from utils.sampling import project_points

    objs = room_object_list(room)
    obj = max(objs, key=lambda o: len(o["idx"]))
    x = torch.tensor(obj["centre"], dtype=torch.float32, device="cuda")[None]
    ga, za = project_points(room.views(np.arange(room.P)), x)        # views whose frustum contains the object
    seen = np.flatnonzero(((za > 0.1) & (ga.abs() < 0.9).all(-1))[:, 0].cpu().numpy())
    S = seen[np.linspace(0, len(seen) - 1, k).astype(int)] if len(seen) >= k else np.arange(k)
    v = room.views(S)
    g, z = project_points(v, x)
    vis = ((z > 0.1) & (g.abs() < 1).all(-1))[:, 0]
    # ours: memory read attention + depth weights + predicted depth
    ours = get_model("dinov2_depth_ae").cuda().eval()
    cap = {}
    h_read = ours.read.attn.register_forward_hook(lambda mod, inp, out: cap.__setitem__("read", attn_weights(mod, inp[0], inp[1])))
    rep = ours(v)
    h_read.remove()
    A = cap["read"].mean((0, 1)).view(k, 14, 18).float().cpu().numpy()          # mean over heads and latents
    dprob = rep["depth"]
    from utils.sampling import sample_maps
    p, valid, zz = sample_maps(dprob, v, x)
    d = ours.log_bins - zz.clamp(min=0.05).log()[..., None]
    from utils.depth import LOG_STEP
    wv = (valid.float() * ((p * torch.exp(-0.5 * (d / LOG_STEP) ** 2)).sum(-1) + 0.05))[:, 0].cpu().numpy()
    wv = wv / max(wv.sum(), 1e-9)
    pred_depth = (dprob * ours.log_bins.exp()[None, :, None, None]).sum(1).cpu().numpy()
    del ours
    # VGGT-style: last global attention, query = the object's patch in the best view
    vm = get_model("dinov2_vggtmini").cuda().eval()
    cap = {}
    hk = vm.glob[-1].attn.register_forward_hook(lambda mod, inp, out: cap.__setitem__("glob", (inp[0], inp[1])))
    vm(v)
    hk.remove()
    best = int(np.argmax(wv)) if wv.max() > 0 else int(vis.nonzero()[0][0])
    gx, gy = g[best, 0].tolist()
    col, row = int(np.clip((gx + 1) / 2 * 18, 0, 17)), int(np.clip((gy + 1) / 2 * 14, 0, 13))
    qi = best * G + row * 18 + col
    qn, kvn = cap["glob"]
    Wg = attn_weights(vm.glob[-1].attn, qn[:, qi:qi + 1], kvn).mean(0)[0].view(k, 14, 18).float().cpu().numpy()
    del vm
    torch.cuda.empty_cache()
    # sensor depth (display only)
    hist = depth_hist(room.pack)[S].astype(np.float32)
    sens = (hist * BINS[None, :, None, None]).sum(1)
    sens[hist.sum(1) < 0.5] = np.nan
    imgs = [np.asarray(Image.open(room.pack / "rgb" / str(room.names[i])).convert("RGB")) for i in S]

    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(5, k, figsize=(2.9 * k, 12.5))
    ext = None
    for j in range(k):
        im = imgs[j]
        H, W = im.shape[:2]
        ext = (0, W, H, 0)
        for r in range(5):
            ax[r, j].axis("off")
        ax[0, j].imshow(im)
        ax[0, j].set_title(f"view {j + 1}" + ("  (query)" if j == best else ""), fontsize=9)
        if vis[j]:
            px, py = (g[j, 0, 0].item() + 1) / 2 * W, (g[j, 0, 1].item() + 1) / 2 * H
            ax[0, j].scatter([px], [py], s=90, facecolors="none", edgecolors="#ffdf00", lw=2)
        ax[1, j].imshow(im); ax[1, j].imshow(A[j], cmap="magma", alpha=0.6, extent=ext, vmin=0, vmax=A.max())
        ax[2, j].imshow(im); ax[2, j].imshow(Wg[j], cmap="magma", alpha=0.6, extent=ext, vmin=0, vmax=Wg.max())
        ax[3, j].imshow(pred_depth[j], cmap="viridis", vmin=0.3, vmax=6)
        ax[4, j].imshow(sens[j], cmap="viridis", vmin=0.3, vmax=6)
        ax[1, j].text(4, H - 8, f"w_v = {wv[j]:.2f}", color="white", fontsize=9, fontweight="bold")
    rows = ["RGB  (yellow: the query object\n" f"'{CLASSES[obj['cls']]}' centre)",
            "OURS: where the memory reads\n(latent attention; w_v = depth-\nbased weight of this view at x)",
            "VGGT-style: global attention\nof the query patch over\nall patches of all views",
            "OURS: predicted depth\n(teacher decoder of the\ndistilled embedding)",
            "sensor depth\n(display only, never input)"]
    for r, t in enumerate(rows):
        ax[r, 0].text(-0.08, 0.5, t, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle(f"What each model highlights: test room {room.vid}, k = {k} views (images + poses only)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0.09, 0, 1, 0.96))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"attention_maps.{e}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {"room": room.vid, "views": S.tolist(), "object": CLASSES[obj["cls"]], "w_v": wv.tolist(), "query_view": best}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot_only", action="store_true")
    p.add_argument("--skip_attention", action="store_true")
    p.add_argument("--attention_only", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "efficiency.json"
    if args.plot_only or args.attention_only:
        res = json.loads(f.read_text())
        plot_efficiency(res)
        if args.attention_only:
            limit_gpu(0.85)
            res["attention"] = attention_figure(Room(PACKS / ROOM, "cuda", "dinov2_vits14"))
            f.write_text(json.dumps(res, indent=1))
        print("replotted")
        return 0
    limit_gpu(0.85)
    room = Room(PACKS / ROOM, "cuda", "dinov2_vits14")
    res = measure(room)
    f.write_text(json.dumps(res, indent=1))
    plot_efficiency(res)
    if not args.skip_attention:
        info = attention_figure(room)
        res["attention"] = info
        f.write_text(json.dumps(res, indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
