"""What dinov2_depth_fuse is TRAINED for, tested on the 20 test rooms (eval/train_fuse.py losses):

  depth  1 - cos(z_hat, z*): per-patch depth embedding distilled from the frozen sensor-depth autoencoder
  occ    its OWN occupancy head (logit > 0), asked during training only about
           seen voxels (observed by the k views) and NEAR-HIDDEN voxels (unseen by the k views, within
           rho = clip(0.1 * room diagonal, 0.6, 1.5) m of the seen surface). FAR voxels were never asked.
  byol   its point feature from k views should match the (EMA) model's feature from all 100 views

Experiments (each one figure, large panels):
  A  depth: metrics over all test frames + baselines, effect of more views, error vs. true depth; large examples
  B  occupancy head by region (seen / near-hidden / far-hidden) vs. k, with our probe and the position-only probe
  C  BYOL target: cosine(feature from k views, feature from 100 views) by region, vs. frozen DINOv2 mean pooling
  D  dense horizontal slices through test rooms: P(occupied) from the model's head at ANY point, for k = 1, 5, 20

  python experiments/trained_objectives.py --exp all     (or A / B / C / D, comma-separated)
Plots: experiments/plots/trained/   numbers: experiments/plots/trained/*.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from eval.probe import OccupancyProbe, probe_logits, readout  # noqa: E402
from models import get_model  # noqa: E402
from models.depth_teacher import DepthTeacher  # noqa: E402
from utils.depth import BINS, hist_from_depth, sensor_depth  # noqa: E402
from utils.hidden_targets import near_radius  # noqa: E402
from utils.paths import CHECKPOINTS  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import expected_depth, show_frame, upright_k  # noqa: E402

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13})
PACKS = ROOT / "data" / "processed" / "packs"
RUN = ROOT / "results" / "performance" / "dinov2_depth_fuse"
OUT = Path(__file__).resolve().parent / "plots" / "trained"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KS = (1, 2, 5, 10, 20)
REGIONS = ("seen", "near", "far")
RNAME = {"seen": "seen by the k views", "near": "near-hidden (trained on)", "far": "far-hidden (never trained on)"}
C_OURS, C_PR, C_B, C_DINO, C_T = "#d1495b", "#2a7de1", "#8a8a8a", "#edae49", "#00798c"
D_FEAT = 384


def free_mem():
    gc.collect()
    torch.cuda.empty_cache()


def load_model():
    return get_model("dinov2_depth_fuse").to(DEV).eval()


def load_probe(s, dim):
    pr = OccupancyProbe(dim, 128).to(DEV)
    pr.load_state_dict(torch.load(RUN / f"probe_{s}.pt", map_location=DEV))
    return pr.eval()


def test_rooms():
    return json.loads((RUN / "split.json").read_text())["test"]


def train_rooms():
    return json.loads((RUN / "split.json").read_text())["train"]


@torch.no_grad()
def query(rep, X, chunk=8192):
    """Model's own answer at points X: feature (N, 384) and occupancy logit (N,)."""
    out = [rep["query"](X[s:s + chunk]) for s in range(0, len(X), chunk)]
    q = torch.cat(out)
    return q[:, :D_FEAT], q[:, -1]


def regions(rm, S):
    """Region of every labelled voxel (room.X order: occ then free) for the view set S, as in training:
    seen = observed by S; near = unseen by S and within rho of the seen surface; far = the rest."""
    so, sf = rm.observed(S)
    rho = near_radius(rm.occ)
    n_o, n_f = len(rm.occ), len(rm.free)
    reg = np.empty(n_o + n_f, dtype="<U4")
    if so.any():
        tree = cKDTree(rm.occ[so])
        d = np.r_[tree.query(rm.occ)[0], tree.query(rm.free)[0]]
    else:
        d = np.full(n_o + n_f, np.inf)
    seen = np.r_[so, sf]
    reg[:] = "far"
    reg[(~seen) & (d <= rho)] = "near"
    reg[seen] = "seen"
    return reg, rho


def region_scores(pred, prob, y, reg):
    out = {}
    for g in REGIONS:
        m = reg == g
        yo, yf = m & (y == 1), m & (y == 0)
        acc_o = pred[yo].mean() if yo.any() else np.nan
        acc_f = (~pred[yf]).mean() if yf.any() else np.nan
        auc = roc_auc_score(y[m], prob[m]) if yo.any() and yf.any() else np.nan
        out[g] = dict(acc_occ=float(acc_o), acc_free=float(acc_f), bal=float(np.nanmean([acc_o, acc_f])),
                      auc=float(auc), n_occ=int(yo.sum()), n_free=int(yf.sum()))
    return out


# ================================================================== A: depth
def patch_depth_gt(depth):
    """(P, H, W) LiDAR -> (P, 14, 18) patch depth (mean in log over the patch histogram), nan if no valid."""
    h = hist_from_depth(depth).astype(np.float32)
    d = expected_depth(h / np.maximum(h.sum(1, keepdims=True), 1e-6))
    d[h.sum(1) < 0.5] = np.nan
    return d


def depth_stats(pred, gt):
    m = np.isfinite(gt)
    p, g = pred[m], gt[m]
    r = np.maximum(p / g, g / p)
    return dict(absrel=float(np.mean(np.abs(p - g) / g)), delta1=float(np.mean(r < 1.25)),
                rmse=float(np.sqrt(np.mean((p - g) ** 2))))


@torch.no_grad()
def exp_A(model, frames_per_room=10):
    teacher = DepthTeacher()
    teacher.load_state_dict(torch.load(CHECKPOINTS / "depth_teacher" / "model.pt", map_location="cpu")["model"])
    teacher.eval()
    # baselines from TRAIN rooms only: a constant depth and a per-patch-location mean (both in log depth)
    logs = []
    for vid in train_rooms()[:80]:
        h = np.load(PACKS / vid / "depth_hist32_14x18.npy").astype(np.float32)
        ok = h.sum(1) > 0.5
        ld = (h * np.log(BINS)[:, None, None]).sum(1) / np.maximum(h.sum(1), 1e-6)
        logs.append(np.where(ok, ld, np.nan))
    logs = np.concatenate(logs)
    const_d = float(np.exp(np.nanmedian(logs)))
    loc_d = np.exp(np.nanmean(logs, 0))
    rows, err_bins, kdep, examples = [], [], {k: [] for k in KS}, {}
    for vid in test_rooms():
        rm = Room(PACKS / vid, DEV, model.token_cache)
        S = np.arange(frames_per_room)
        lid = sensor_depth(rm.pack)
        gt = patch_depth_gt(lid[S])
        rep = model(rm.views(S))
        ours = expected_depth(rep["depth"].cpu().numpy())
        zt = teacher.encode(torch.from_numpy(lid[S]).float())
        tp = F.softmax(teacher.decode(zt.permute(0, 2, 3, 1)), -1).permute(0, 3, 1, 2).numpy()
        tea = expected_depth(tp)
        r = dict(vid=vid, ours=depth_stats(ours, gt), teacher=depth_stats(tea, gt),
                 const=depth_stats(np.full_like(gt, const_d), gt), loc=depth_stats(np.broadcast_to(loc_d, gt.shape), gt))
        rows.append(r)
        m = np.isfinite(gt)
        err_bins.append(np.stack([gt[m], np.abs(ours[m] - gt[m]) / gt[m]], 1))
        for k in KS:                                   # depth of frame 0 with k views of context
            rk = model(rm.views(np.arange(k)))
            d0 = expected_depth(rk["depth"][0:1].cpu().numpy())
            kdep[k].append(depth_stats(d0, patch_depth_gt(lid[:1]))["absrel"])
        if len(examples) < 3:
            examples[vid] = dict(rgb=[np.rot90(np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(
                rm.pack / "rgb" / str(rm.names[i]))), upright_k(rm)) for i in (0, 3, 6, 9)],
                lid=[np.rot90(np.where(lid[i] > 0, lid[i], np.nan), upright_k(rm)) for i in (0, 3, 6, 9)],
                ours=[np.rot90(ours[i], upright_k(rm)) for i in (0, 3, 6, 9)],
                tea=[np.rot90(tea[i], upright_k(rm)) for i in (0, 3, 6, 9)],
                gt=[np.rot90(gt[i], upright_k(rm)) for i in (0, 3, 6, 9)])
        del rm, rep
        free_mem()
    (OUT / "A_depth.json").write_text(json.dumps(dict(rows=rows, kdep={k: v for k, v in kdep.items()},
                                                      const_depth=const_d), indent=1))
    # ---- figure A1: metrics
    fig, ax = plt.subplots(1, 3, figsize=(24, 7.5))
    names = [("ours", "OURS (RGB + pose)", C_OURS), ("teacher", "teacher AE (sees LiDAR: ceiling)", C_T),
             ("loc", "train prior per patch location", C_B), ("const", f"train constant {const_d:.1f} m", "#cccccc")]
    for j, (met, lab) in enumerate((("absrel", "abs. rel. error (lower = better)"), ("delta1", "δ < 1.25 (higher = better)"))):
        a = ax[j]
        x = np.arange(len(rows))
        for i, (key, nm, col) in enumerate(names):
            v = [r[key][met] for r in rows]
            a.bar(x + (i - 1.5) * 0.2, v, 0.2, color=col, label=f"{nm}: mean {np.mean(v):.2f}")
        a.set_xticks(x, [r["vid"] for r in rows], rotation=70, fontsize=10)
        a.set_ylabel(lab)
        a.set_title(f"per test room, {frames_per_room} frames each (patch level, 14×18)", pad=70)
        a.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    eb = np.concatenate(err_bins)
    edges = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 8])
    idx = np.digitize(eb[:, 0], edges) - 1
    med = [np.median(eb[idx == i, 1]) if (idx == i).any() else np.nan for i in range(len(edges) - 1)]
    cnt = [(idx == i).sum() for i in range(len(edges) - 1)]
    a = ax[2]
    a.bar(range(len(med)), med, color=C_OURS)
    for i, (m_, c_) in enumerate(zip(med, cnt)):
        a.text(i, m_ + 0.01, f"{m_:.2f}\nn={c_}", ha="center", fontsize=10)
    a.set_xticks(range(len(med)), [f"{edges[i]:.2g}-{edges[i + 1]:.2g}" for i in range(len(med))])
    a.set_xlabel("true depth (m)")
    a.set_ylabel("median abs. rel. error (ours)")
    a.set_title("where depth fails: error by true depth")
    a.spines[["top", "right"]].set_visible(False)
    ins = a.inset_axes([0.55, 0.55, 0.42, 0.4])
    ins.plot(KS, [np.mean(kdep[k]) for k in KS], "o-", color=C_OURS)
    ins.set_xscale("log"); ins.set_xticks(KS, [str(k) for k in KS], fontsize=9)
    ins.set_title("frame 0 abs.rel vs. views of context", fontsize=10)
    ins.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "A1_depth_metrics.png", dpi=150)
    plt.close(fig)
    # ---- figure A2: large examples, one figure per room
    for vid, e in examples.items():
        land = e["rgb"][0].shape[0] < e["rgb"][0].shape[1]
        fig, axx = plt.subplots(5, 5, figsize=(26, 20) if land else (21, 27),
                                gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.05]})
        ax, cb_ax = axx[:4], axx[4]
        for a in cb_ax:
            a.axis("off")
        for r in range(4):
            ax[r, 0].imshow(e["rgb"][r])
            for c, (img, t) in enumerate(((e["lid"][r], "LiDAR (target, not input)"), (e["tea"][r], "teacher AE reconstruction"),
                                          (e["ours"][r], "OURS from RGB + pose"))):
                h = ax[r, c + 1].imshow(img, cmap="turbo", vmin=0.3, vmax=6)
                ax[r, c + 1].set_title(t if r == 0 else "")
            rel = np.abs(e["ours"][r] - e["gt"][r]) / e["gt"][r]
            h2 = ax[r, 4].imshow(rel, cmap="magma", vmin=0, vmax=0.6)
            ax[r, 4].set_title(f"abs. rel. error: mean {np.nanmean(rel):.2f}")
            ax[r, 0].set_title("RGB input" if r == 0 else "")
            for a in ax[r]:
                a.set_xticks([]); a.set_yticks([])
        cb_ax[2].axis("on")
        cb_ax[4].axis("on")
        fig.colorbar(h, cax=cb_ax[2], orientation="horizontal", label="depth (m), columns 2-4")
        fig.colorbar(h2, cax=cb_ax[4], orientation="horizontal", label="abs. rel. error")
        fig.suptitle(f"Depth objective, test room {vid}: frames 0, 3, 6, 9 of a 10-view set", fontsize=18)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(OUT / f"A2_depth_examples_{vid}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    print("A: ours absrel %.3f teacher %.3f loc %.3f const %.3f" % tuple(
        np.mean([r[k]["absrel"] for r in rows]) for k in ("ours", "teacher", "loc", "const")))


# ================================================================== B + C: occupancy head and BYOL features
@torch.no_grad()
def exp_BC(model, nC=3000, k_ref=50):          # training teacher: <= 52 views
    probeR = load_probe("R", model.out_dim + model.query_dim)
    probeB = load_probe("B", 0)
    dino = get_model("dinov2").to(DEV).eval()
    resB, resC = [], []
    rng = np.random.default_rng(0)
    for vid in test_rooms():
        rm = Room(PACKS / vid, DEV, model.token_cache)
        y = rm.y.cpu().numpy().astype(int)
        N = len(y)
        idxC = rng.choice(N, min(nC, N), replace=False)
        XC = rm.X[idxC]
        Sref = np.arange(min(k_ref, rm.P))
        vref = rm.views(Sref)
        with torch.autocast("cuda", dtype=torch.bfloat16):            # as in training (100 views in fp32: OOM)
            f_ref, _ = query(model(vref), XC, chunk=1024)
        d_ref = readout(dino(vref), vref, XC)[:, :D_FEAT]
        free_mem()
        for k in KS:
            S = np.arange(k)
            views = rm.views(S)
            rep = model(views)
            feat, logit = query(rep, rm.X)
            reg, rho = regions(rm, S)
            lg = logit.float().cpu().numpy()
            row = dict(vid=vid, k=k, rho=rho,
                       head=region_scores(lg > 0, lg, y, reg))
            pR = torch.sigmoid(probe_logits(probeR, rep, views, rm.X)).cpu().numpy()
            row["probeR"] = region_scores(pR > probeR.threshold.item(), pR, y, reg)
            pB = torch.sigmoid(probe_logits(probeB, None, views, rm.X)).cpu().numpy()
            row["probeB"] = region_scores(pB > probeB.threshold.item(), pB, y, reg)
            resB.append(row)
            cos_o = F.cosine_similarity(feat[idxC].float(), f_ref.float(), dim=-1).cpu().numpy()
            dk = readout(dino(views), views, XC)[:, :D_FEAT]
            cos_d = F.cosine_similarity(dk.float(), d_ref.float(), dim=-1).cpu().numpy()   # 0 where no view sees x
            # collapse check: the same k-view feature against the 50-view feature of a DIFFERENT random point
            perm = torch.from_numpy(np.random.default_rng(k).permutation(len(idxC))).to(DEV)
            sh_o = F.cosine_similarity(feat[idxC].float(), f_ref.float()[perm], dim=-1).cpu().numpy()
            sh_d = F.cosine_similarity(dk.float(), d_ref.float()[perm], dim=-1).cpu().numpy()
            rc = dict(vid=vid, k=k)
            for g in REGIONS:
                m = reg[idxC] == g
                f = lambda v: float(v[m].mean()) if m.any() else np.nan
                rc[g] = dict(ours=f(cos_o), dino=f(cos_d), ours_sh=f(sh_o), dino_sh=f(sh_d), n=int(m.sum()))
            resC.append(rc)
            del rep, feat
            free_mem()
        print(f"  B/C room {vid} done", flush=True)
        del rm
        free_mem()
    (OUT / "B_occupancy.json").write_text(json.dumps(resB, indent=1))
    (OUT / "C_byol.json").write_text(json.dumps(resC, indent=1))
    plot_B(resB)
    plot_C(resC, k_ref)


def mean_se(rows, k, path):
    v = np.array([path(r) for r in rows if r["k"] == k], float)
    v = v[np.isfinite(v)]
    return (v.mean(), v.std() / math.sqrt(len(v))) if len(v) else (np.nan, np.nan)


def plot_B(res):
    fig, ax = plt.subplots(3, 3, figsize=(24, 19), sharex=True)
    srcs = [("head", "OURS: own occupancy head (trained)", C_OURS, "-"),
            ("probeR", "probe on our features", C_PR, "--"),
            ("probeB", "position-only probe (control)", C_B, ":")]
    for c, g in enumerate(REGIONS):
        for key, nm, col, ls in srcs:
            for r_, (met, lab) in enumerate((("bal", "balanced accuracy"), ("auc", "AUC (threshold-free)"))):
                ms = np.array([mean_se(res, k, lambda r: r[key][g][met]) for k in KS])
                ax[r_, c].errorbar(KS, ms[:, 0], ms[:, 1], color=col, ls=ls, marker="o", lw=2.5, capsize=4, label=nm)
                ax[r_, c].set_ylabel(lab if c == 0 else "")
        ms_o = np.array([mean_se(res, k, lambda r: r["head"][g]["acc_occ"]) for k in KS])
        ms_f = np.array([mean_se(res, k, lambda r: r["head"][g]["acc_free"]) for k in KS])
        ax[2, c].errorbar(KS, ms_o[:, 0], ms_o[:, 1], color=C_OURS, marker="s", lw=2.5, capsize=4,
                          label="OURS head: accuracy on SURFACE voxels")
        ax[2, c].errorbar(KS, ms_f[:, 0], ms_f[:, 1], color=C_OURS, marker="^", ls="--", lw=2.5, capsize=4,
                          label="OURS head: accuracy on EMPTY voxels")
        ax[2, c].set_ylabel("per-class accuracy" if c == 0 else "")
        n_o = np.mean([r["head"][g]["n_occ"] for r in res if r["k"] == 5])
        n_f = np.mean([r["head"][g]["n_free"] for r in res if r["k"] == 5])
        ax[0, c].set_title(f"{RNAME[g]}\n(k=5: ~{n_o:.0f} surface / {n_f:.0f} empty voxels per room)")
        for a in ax[:, c]:
            a.axhline(0.5, color="k", lw=0.8, ls=":")
            a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS])
            a.set_ylim(0.3, 1.0)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        ax[2, c].set_xlabel("k given views")
    ax[0, 0].legend(loc="lower right")
    ax[2, 0].legend(loc="lower right")
    rho = np.mean([r["rho"] for r in res])
    fig.suptitle(f"Occupancy objective, 20 test rooms (mean ± SE). near-hidden = unseen but within ρ of the seen "
                 f"surface (ρ = 0.6-1.5 m, mean {rho:.2f} m); dotted line = chance", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "B1_occupancy_by_region.png", dpi=130)
    plt.close(fig)


def plot_C(res, k_ref):
    fig, ax = plt.subplots(2, 3, figsize=(24, 14), sharex=True)
    for c, g in enumerate(REGIONS):
        for key, nm, col in (("ours", "OURS point feature (BYOL-trained)", C_OURS),
                             ("dino", "frozen DINOv2, mean over views that see x", C_DINO)):
            ms = np.array([mean_se(res, k, lambda r: r[g][key]) for k in KS])
            sh = np.array([mean_se(res, k, lambda r: r[g][key + "_sh"]) for k in KS])
            gap = np.array([mean_se(res, k, lambda r: r[g][key] - r[g][key + "_sh"]) for k in KS])
            ax[0, c].errorbar(KS, ms[:, 0], ms[:, 1], color=col, marker="o", lw=2.5, capsize=4, label=f"{nm}: same point")
            ax[0, c].errorbar(KS, sh[:, 0], sh[:, 1], color=col, marker="x", ls=":", lw=2, capsize=4,
                              label=f"{nm}: a DIFFERENT point (collapse check)")
            ax[1, c].errorbar(KS, gap[:, 0], gap[:, 1], color=col, marker="o", lw=2.5, capsize=4, label=nm)
        ax[0, c].set_title(RNAME[g])
        ax[1, c].set_xlabel("k given views")
        for a in ax[:, c]:
            a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS])
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        ax[0, c].set_ylim(-0.05, 1.0)
        ax[1, c].set_ylim(-0.05, 0.6)
    ax[0, 0].set_ylabel(f"cosine(feature from k views,\nfeature from {k_ref} views)")
    ax[1, 0].set_ylabel("point-specific part:\nsame point − different point")
    ax[0, 0].legend(loc="lower right", fontsize=11)
    ax[1, 0].legend(loc="upper left", fontsize=12)
    fig.suptitle(f"BYOL objective: is the k-view representation close to the {k_ref}-view one, and is that "
                 f"specific to the point? (DINOv2 = 0 where no given view sees x)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "C1_byol_feature_convergence.png", dpi=140)
    plt.close(fig)


# ================================================================== D: dense slices
@torch.no_grad()
def exp_D(model, rooms=None, ks=(1, 5, 20), height=0.6, step=0.05):
    rooms = rooms or test_rooms()[:2]
    cmap_gt = ListedColormap(["#ffffff", "#cfe3f7", "#222222"])       # unobserved, empty, surface
    for vid in rooms:
        rm = Room(PACKS / vid, DEV, model.token_cache)
        occ, free = rm.occ, rm.free
        floor = np.percentile(occ[:, 2], 3)
        z = floor + height
        v = float(np.load(rm.pack / "pack.npz")["voxel"])
        lo, hi = occ[:, :2].min(0) - 0.3, occ[:, :2].max(0) + 0.3
        gx, gy = np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)
        G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        P3 = torch.tensor(np.c_[G, np.full(len(G), z)], dtype=torch.float32, device=DEV)
        ext = [lo[0], hi[0], lo[1], hi[1]]
        sl_o = np.abs(occ[:, 2] - z) < v / 2
        sl_f = np.abs(free[:, 2] - z) < v / 2
        fig, ax = plt.subplots(len(ks), 3, figsize=(27, 8.6 * len(ks)))
        for r, k in enumerate(ks):
            S = np.arange(k)
            rep = model(rm.views(S))
            _, lg = query(rep, P3)
            prob = torch.sigmoid(lg.float()).cpu().numpy().reshape(len(gy), len(gx))
            reg, rho = regions(rm, S)
            so, sf = rm.observed(S)
            # (1) what the k views observed on this slice, over the truth
            a = ax[r, 0]
            a.scatter(free[sl_f, 0], free[sl_f, 1], s=14, marker="s", c="#e8eef5", lw=0)
            a.scatter(occ[sl_o, 0], occ[sl_o, 1], s=14, marker="s", c="#bbbbbb", lw=0)
            a.scatter(free[sl_f & sf, 0], free[sl_f & sf, 1], s=14, marker="s", c="#7fb3e6", lw=0)
            a.scatter(occ[sl_o & so, 0], occ[sl_o & so, 1], s=14, marker="s", c="#111111", lw=0)
            cam = rm.C[S].cpu().numpy()
            fwd = rm.R[S][:, :, 2].cpu().numpy()
            a.quiver(cam[:, 0], cam[:, 1], fwd[:, 0], fwd[:, 1], color="#d1495b", scale=12, width=0.006)
            a.set_title(f"k = {k}: truth; DARK = observed by the k views\nblack surface, blue empty, arrows = cameras")
            # (2) model P(occupied) everywhere on the plane
            a = ax[r, 1]
            h = a.imshow(prob, origin="lower", extent=ext, cmap="RdBu_r", vmin=0, vmax=1)
            a.scatter(occ[sl_o, 0], occ[sl_o, 1], s=4, c="k", lw=0, alpha=0.6)
            tree = cKDTree(occ[so]) if so.any() else None
            if tree is not None:
                dist = tree.query(np.c_[G, np.full(len(G), z)])[0].reshape(len(gy), len(gx))
                a.contour(gx, gy, dist, levels=[rho], colors="#00a651", linewidths=2.5)
            a.set_title(f"OURS head: P(surface) everywhere\ndots = true surface, green = band edge ρ = {rho:.2f} m")
            fig.colorbar(h, ax=a, fraction=0.04)
            # (3) voxel errors by region
            a = ax[r, 2]
            pv = torch.sigmoid(query(rep, rm.X)[1].float()).cpu().numpy() > 0.5
            y = rm.y.cpu().numpy() == 1
            sl = np.r_[sl_o, sl_f]
            XY = np.r_[occ, free][:, :2]
            colors = {("TP"): "#1a9e4b", ("FN"): "#f39c12", ("FP"): "#e377c2"}
            for name, m in (("TP", pv & y), ("FN", ~pv & y), ("FP", pv & ~y)):
                for g, mk in (("seen", "s"), ("near", "o"), ("far", "^")):
                    mm = m & sl & (reg == g)
                    a.scatter(XY[mm, 0], XY[mm, 1], s=16, marker=mk, c=colors[name], lw=0,
                              label=f"{name} {g}" if r == 0 else None)
            sc = {g: region_scores(pv, pv.astype(float), y.astype(int), reg)[g]["bal"] for g in REGIONS}
            a.set_title(f"green hit, orange miss, pink false alarm\n■ seen ● near ▲ far | bal. acc "
                        f"{sc['seen']:.2f} / {sc['near']:.2f} / {sc['far']:.2f}")
            for a in ax[r]:
                a.set_aspect("equal"); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
                a.set_xticks([]); a.set_yticks([])
            del rep
            free_mem()
        fig.suptitle(f"Test room {vid}: horizontal slice {height:.1f} m above the floor", fontsize=20)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(OUT / f"D_slices_{vid}.png", dpi=100)
        plt.close(fig)
        del rm
        free_mem()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    want = {"A", "B", "C", "D"} if a.exp == "all" else set(a.exp.upper().split(","))
    model = load_model()
    if "A" in want:
        exp_A(model)
    if want & {"B", "C"}:
        exp_BC(model)
    if "D" in want:
        exp_D(model)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
