"""Qualitative analysis: what the model predicts from 1 frame and from a set of k frames, and whether the
hidden objects it reports were really absent from the frames it was given.

  exp1  one frame:      input RGB | LiDAR (reference, not given) | model depth | top-down prediction | a new view
  exp2  set of frames:  the same room for k = 1, 2, 5, 10, 20 (top-down map + one fixed new view + shares)
  exp3  hidden objects: random sample of objects the k = 5 views did not see; each row shows the 5 given
                        frames with the object's box drawn in (and how many of its voxels each frame sees),
                        then a new frame >= 2 s from every given frame with ours vs. the position-only probe
  exp4  all hidden objects in all test rooms (k = 5): predicted share vs. seen share, ours vs. control

  python experiments/qualitative.py --exp all          (or 1 / 2 / 3 / 4)
Model: dinov2_depth_fuse with its fitted probes (results/performance/dinov2_depth_fuse/). Plots: experiments/plots/
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval.probe import OccupancyProbe  # noqa: E402
from models import get_model  # noqa: E402
from utils.depth import sensor_depth  # noqa: E402
from utils.object_eval import ALPHA  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import (draw_box, dt_to_given, expected_depth, far_frames, frame_sees,  # noqa: E402
                             object_boxes_aligned, object_rows, predict, show_frame, upright_k)

PACKS = ROOT / "data" / "processed" / "packs"
RUN = ROOT / "results" / "performance" / "dinov2_depth_fuse"
OUT = Path(__file__).resolve().parent / "plots"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MIN_DT = 2.0                       # seconds between a "new view" and every given frame
C_SEEN, C_INFER, C_MISS, C_FA = "#2a7de1", "#1a9e4b", "#f39c12", "#e377c2"
LEGEND = [Line2D([], [], ls="", marker="s", color=C_SEEN, label="surface, seen + predicted"),
          Line2D([], [], ls="", marker="s", color=C_INFER, label="surface, NOT seen, predicted (inferred)"),
          Line2D([], [], ls="", marker="s", color=C_MISS, label="surface, missed"),
          Line2D([], [], ls="", marker="x", color=C_FA, label="empty space predicted as surface (false alarm)"),
          Line2D([], [], ls="", marker="^", color="k", label="given camera")]


def load():
    model = get_model("dinov2_depth_fuse").to(DEV).eval()
    probes = {}
    for s, dim in (("R", model.out_dim + getattr(model, "query_dim", 0)), ("B", 0)):
        pr = OccupancyProbe(dim, 128).to(DEV)
        pr.load_state_dict(torch.load(RUN / f"probe_{s}.pt", map_location=DEV))
        probes[s] = pr.eval()
    test = json.loads((RUN / "split.json").read_text())["test"]
    return model, probes, test


def room(vid, model):
    return Room(PACKS / vid, DEV, model.token_cache)


# ------------------------------------------------------------------ drawing
def categories(rm, res):
    """Boolean masks over occ voxels (seen+pred, unseen+pred, missed) and over free voxels (false alarm)."""
    n = len(rm.occ)
    P = res["P"][:n]
    return P & res["seen"], P & ~res["seen"], ~P, res["P"][n:]


def unseen_stats(rm, res) -> dict:
    """In the space NO given view observed (surface not seen, empty space not seen as empty):
    precision of 'surface' predictions there vs. the base rate (share of that space that is surface).
    Precision near the base rate = filling, not locating."""
    n = len(rm.occ)
    y = np.r_[np.ones(n, bool), np.zeros(len(rm.free), bool)]
    un = np.r_[~res["seen"], ~res["seen_free"]]
    P = res["P"]
    tp = (P & un & y).sum()
    return dict(prec=tp / max((P & un).sum(), 1), base=y[un].mean(), recall=tp / max((un & y).sum(), 1),
                pred_share=(P & un).mean() / max(un.mean(), 1e-9))


def topdown(ax, rm, res, S, title):
    """Bird's-eye view without floor and ceiling (they would cover the furniture); false alarms on top."""
    occ, free = rm.occ, rm.free
    z0, z1 = np.percentile(occ[:, 2], 3) + 0.2, np.percentile(occ[:, 2], 85)
    ko, kf = (occ[:, 2] > z0) & (occ[:, 2] < z1), (free[:, 2] > z0) & (free[:, 2] < z1)
    sp, ip, ms, fa = categories(rm, res)
    for m, c in ((ms, C_MISS), (sp, C_SEEN), (ip, C_INFER)):
        ax.scatter(occ[m & ko, 0], occ[m & ko, 1], s=2.5, c=c, lw=0)
    ax.scatter(free[fa & kf, 0], free[fa & kf, 1], s=3, marker="x", c=C_FA, lw=0.5, alpha=0.6)
    cam = rm.C[np.asarray(S)].cpu().numpy()
    ax.scatter(cam[:, 0], cam[:, 1], marker="^", s=40, c="k", zorder=5)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    u = unseen_stats(rm, res)
    ax.set_title(f"{title}\nunseen space: precision {u['prec']:.0%} vs base rate {u['base']:.0%}, "
                 f"recall {u['recall']:.0%}", fontsize=8.5)


def new_view(ax, rm, res, f, S, title):
    """Frame f (not given): every voxel it observes, coloured by what the model predicted from S."""
    to_img = show_frame(ax, rm, f)
    occ_f, free_f = frame_sees(rm, f, "occ"), frame_sees(rm, f, "free")
    sp, ip, ms, fa = categories(rm, res)
    fr = free_f[fa[free_f]]
    uv, ok = to_img(rm.free[fr])
    ax.scatter(uv[ok, 0], uv[ok, 1], s=5, marker="x", c=C_FA, lw=0.6, alpha=0.8)
    for m, c in ((ms, C_MISS), (sp, C_SEEN), (ip, C_INFER)):
        v = occ_f[m[occ_f]]
        uv, ok = to_img(rm.occ[v])
        ax.scatter(uv[ok, 0], uv[ok, 1], s=4, c=c, lw=0, alpha=0.8)
    n = len(occ_f)
    share = lambda m: m[occ_f].sum() / max(n, 1)
    ax.set_title(f"{title}\nnew frame {f}, {dt_to_given(rm, f, S):.0f} s from nearest given frame\n"
                 f"its surface: seen {share(sp):.0%} | inferred {share(ip):.0%} | missed {share(ms):.0%}", fontsize=8)


def pick_new_view(rm, S, ref=None):
    """Neutral choice of a new view: >= MIN_DT from every given frame, the one observing the most surface
    voxels that none of the `ref` frames (default: S) saw. Returns None if no frame qualifies."""
    cand = far_frames(rm, S, MIN_DT)
    if not len(cand):
        return None
    ref = S if ref is None else ref
    seen = np.zeros(len(rm.occ), bool)
    for i in ref:
        seen[frame_sees(rm, i)] = True
    return int(max(cand, key=lambda f: (~seen[frame_sees(rm, f)]).sum()))


# ------------------------------------------------------------------ experiments
def exp1(model, probes, test, rooms=4):
    """One frame (the first frame of the greedy pool) per room, first `rooms` test rooms in list order."""
    fig, ax = plt.subplots(rooms, 5, figsize=(20, 3.9 * rooms), gridspec_kw={"width_ratios": [1, 1, 1, 1.25, 1]})
    for r, vid in enumerate(test[:rooms]):
        rm = room(vid, model)
        S = [0]
        res = predict(rm, model, probes["R"], S)
        k = upright_k(rm)
        show_frame(ax[r, 0], rm, 0)
        ax[r, 0].set_title(f"room {vid}: the ONE input frame", fontsize=9)
        lid = sensor_depth(rm.pack)[0]
        ax[r, 1].imshow(np.rot90(np.where(lid > 0, lid, np.nan), k), cmap="turbo", vmin=0.3, vmax=5)
        ax[r, 1].set_title("LiDAR depth (reference, NOT given)", fontsize=9)
        d = expected_depth(res["rep"]["depth"][0].cpu().numpy())
        err = np.abs(np.asarray(torch.nn.functional.interpolate(torch.tensor(d)[None, None], size=lid.shape,
                                                               mode="nearest")[0, 0]) - lid)[lid > 0].mean()
        ax[r, 2].imshow(np.rot90(d, k), cmap="turbo", vmin=0.3, vmax=5)
        ax[r, 2].set_title(f"model depth from RGB + pose\n(mean error {err:.2f} m)", fontsize=9)
        for a in ax[r, 1:3]:
            a.set_xticks([]); a.set_yticks([])
        topdown(ax[r, 3], rm, res, S, "top-down: predicted surface from 1 frame\n(floor and ceiling removed)")
        f = pick_new_view(rm, S)
        new_view(ax[r, 4], rm, res, f, S, "predictions seen from a new view")
    fig.legend(handles=LEGEND, loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "exp1_single_frame.png", dpi=130)
    plt.close(fig)


def exp2(model, probes, test, rooms=2, ks=(1, 2, 5, 10, 20)):
    """Set of frames: greedy prefix of k frames, same room, one fixed new view for every k."""
    for vid in test[:rooms]:
        rm = room(vid, model)
        f = pick_new_view(rm, list(range(max(ks))), ref=[0])
        fig, ax = plt.subplots(3, len(ks), figsize=(4.2 * len(ks), 12.5),
                               gridspec_kw={"height_ratios": [1.15, 1, 0.55]})
        shares = []
        for c, k in enumerate(ks):
            S = list(range(k))
            res = predict(rm, model, probes["R"], S)
            topdown(ax[0, c], rm, res, S, f"k = {k} given frames")
            new_view(ax[1, c], rm, res, f, S, f"k = {k}")
            sp, ip, ms, fa = categories(rm, res)
            n = len(rm.occ)
            u = unseen_stats(rm, res)
            shares.append([sp.sum() / n, ip.sum() / n, ms.sum() / n, fa.sum() / n, u["prec"], u["base"]])
        sh = np.array(shares)
        gs = ax[2, 0].get_gridspec()
        for a in ax[2]:
            a.remove()
        ab = fig.add_subplot(gs[2, :])
        x = np.arange(len(ks))
        bottom = np.zeros(len(ks))
        for j, (lab, col) in enumerate(zip(["seen + predicted", "NOT seen, predicted (inferred)", "missed"],
                                           [C_SEEN, C_INFER, C_MISS])):
            ab.bar(x - 0.18, sh[:, j], 0.34, bottom=bottom, color=col, label=lab)
            for xi, b, v in zip(x, bottom, sh[:, j]):
                if v > 0.04:
                    ab.text(xi - 0.18, b + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
            bottom += sh[:, j]
        ab.bar(x + 0.18, sh[:, 3], 0.34, color=C_FA, label="false alarms (as share of true surface)")
        for xi, v in zip(x, sh[:, 3]):
            ab.text(xi + 0.18, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
        ab.set_xticks(x, [f"k = {k}\nunseen space: precision {p_:.0%} (base rate {b_:.0%})"
                          for k, p_, b_ in zip(ks, sh[:, 4], sh[:, 5])], fontsize=8)
        ab.set_ylabel("share of the room's true surface")
        ab.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False)
        ab.spines[["top", "right"]].set_visible(False)
        fig.legend(handles=LEGEND, loc="lower center", ncol=5, fontsize=10, frameon=False)
        fig.suptitle(f"room {vid}: what the model predicts as more frames are given (greedy order)", fontsize=12)
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        fig.savefig(OUT / f"exp2_frame_sets_{vid}.png", dpi=120)
        plt.close(fig)


def hidden_objects(model, probes, test, k=5):
    """Every object that the k given frames saw less than ALPHA of, in all test rooms."""
    out = []
    for vid in test:
        rm = room(vid, model)
        S = list(range(k))
        rR = predict(rm, model, probes["R"], S)
        rB = predict(rm, None, probes["B"], S)
        boxes = object_boxes_aligned(rm)
        for i, (a, b) in enumerate(zip(object_rows(rm, rR), object_rows(rm, rB))):
            per_frame = [int(np.isin(frame_sees(rm, s), a["surf"]).sum()) for s in S]
            out.append(dict(vid=vid, i=i, label=a["label"], vis=a["vis"], cov=a["cov"], prec=a["prec"],
                            found=a["found"], cov_B=b["cov"], prec_B=b["prec"], found_B=b["found"],
                            n_surf=len(a["surf"]) + len(a["extra"]), seen_per_frame=per_frame,
                            hidden=a["vis"] < ALPHA, box=boxes[i], surf=a["surf"], extra=a["extra"]))
        del rm, rR, rB                                   # low-RAM machine: free each room before the next
        gc.collect()
        torch.cuda.empty_cache()
    return out


def object_view(ax, rm, res, o, f, S, title):
    to_img = show_frame(ax, rm, f)
    s, e = o["surf"], o["extra"]
    n = len(rm.occ)
    P = res["P"][:n]
    E = rm._extra_X.cpu().numpy()
    hit = np.r_[rm.occ[s[P[s]]], E[e[res["PE"][e]]] if len(e) else np.zeros((0, 3))]
    miss = np.r_[rm.occ[s[~P[s]]], E[e[~res["PE"][e]]] if len(e) else np.zeros((0, 3))]
    for pts, c in ((miss, C_MISS), (hit, C_INFER)):
        uv, ok = to_img(pts)
        ax.scatter(uv[ok, 0], uv[ok, 1], s=9, c=c, edgecolors="k", linewidths=0.2)
    draw_box(ax, to_img, o["box"], color="white", lw=1.0)
    ax.set_title(title, fontsize=8)


def exp3(model, probes, test, rows=6, k=5, seed=0, objs=None):
    """Random sample (seeded) of objects the k given frames saw < 10% of: no hand picking."""
    objs = objs or hidden_objects(model, probes, test, k)
    pool = [o for o in objs if o["vis"] < 0.10]
    rng = np.random.default_rng(seed)
    pick = [pool[i] for i in rng.choice(len(pool), min(rows, len(pool)), replace=False)]
    fig, ax = plt.subplots(len(pick), k + 2, figsize=(2.6 * (k + 2), 3.3 * len(pick)))
    S = list(range(k))
    for r, o in enumerate(pick):
        rm = room(o["vid"], model)
        res = predict(rm, model, probes["R"], S)
        resB = predict(rm, None, probes["B"], S)
        for c, s in enumerate(S):
            to_img = show_frame(ax[r, c], rm, s)
            draw_box(ax[r, c], to_img, o["box"], color="red", lw=1.0, ls="--")
            ax[r, c].set_title(f"given frame {s}: sees {o['seen_per_frame'][c]} of\n"
                               f"its {o['n_surf']} voxels", fontsize=8)
        cand = far_frames(rm, S, MIN_DT)
        f = int(max(cand, key=lambda j: np.isin(frame_sees(rm, j), o["surf"]).sum()))
        dt = dt_to_given(rm, f, S)
        object_view(ax[r, k], rm, res, o, f, S,
                    f"OURS: {o['cov']:.0%} predicted, prec {o['prec']:.0%}\n-> {'FOUND' if o['found'] else 'not found'}"
                    f" | new frame, {dt:.0f} s away")
        object_view(ax[r, k + 1], rm, resB, o, f, S,
                    f"CONTROL (position only): {o['cov_B']:.0%}, prec {o['prec_B']:.0%}\n-> "
                    f"{'FOUND' if o['found_B'] else 'not found'}")
        ax[r, 0].set_ylabel(f"{o['label']}\nroom {o['vid']}", fontsize=10)
    fig.legend(handles=[Line2D([], [], color="red", ls="--", label="object box (drawn through walls)"),
                        Line2D([], [], ls="", marker="o", color=C_INFER, label="object surface predicted"),
                        Line2D([], [], ls="", marker="o", color=C_MISS, label="object surface missed")],
               loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT / f"exp3_hidden_objects_k{k}.png", dpi=120)
    plt.close(fig)


def exp4(model, probes, test, k=5, objs=None):
    objs = objs or hidden_objects(model, probes, test, k)
    hid = [o for o in objs if o["hidden"]]
    vis = np.array([o["vis"] for o in hid])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for a, key, name in ((ax[0], "", "OURS"), (ax[1], "_B", "CONTROL: position-only probe")):
        cov = np.array([o["cov" + key] for o in hid])
        fd = np.array([o["found" + key] for o in hid])
        a.scatter(vis[~fd], cov[~fd], s=22, c="#999999", label=f"not found ({(~fd).sum()})")
        a.scatter(vis[fd], cov[fd], s=26, c=C_INFER, label=f"found ({fd.sum()})")
        a.axhline(ALPHA, color="k", lw=0.8, ls=":")
        a.set_xlabel(f"share of the object's surface the {k} given frames saw")
        a.set_ylabel("share of its surface predicted")
        a.set_title(f"{name}: {len(hid)} hidden objects, 20 test rooms, k = {k}\nfound = >= 70% predicted "
                    f"AND >= 50% precision nearby", fontsize=10)
        a.legend(fontsize=9, loc="lower right")
        a.set_xlim(-0.03, 0.73); a.set_ylim(-0.03, 1.03)
        a.spines[["top", "right"]].set_visible(False)
    bins = [(0, 0.001, "0% seen"), (0.001, 0.35, "1-35% seen"), (0.35, ALPHA, "35-70% seen")]
    lab, ours, ctrl, ns = [], [], [], []
    for lo, hi, name in bins:
        m = [o for o in hid if lo <= o["vis"] < hi]
        lab.append(f"{name}\n(n={len(m)})")
        ours.append(np.mean([o["found"] for o in m]) if m else np.nan)
        ctrl.append(np.mean([o["found_B"] for o in m]) if m else np.nan)
    x = np.arange(len(bins))
    ax[2].bar(x - 0.2, ours, 0.38, color=C_INFER, label="ours")
    ax[2].bar(x + 0.2, ctrl, 0.38, color="#999999", label="control (position only)")
    for xi, a_, b_ in zip(x, ours, ctrl):
        ax[2].text(xi - 0.2, a_ + 0.02, f"{a_:.0%}", ha="center", fontsize=9)
        ax[2].text(xi + 0.2, b_ + 0.02, f"{b_:.0%}", ha="center", fontsize=9)
    ax[2].set_xticks(x, lab, fontsize=9)
    ax[2].set_ylabel("share of hidden objects found")
    ax[2].set_ylim(0, 1)
    ax[2].legend(fontsize=9)
    ax[2].spines[["top", "right"]].set_visible(False)
    ax[2].set_title("found rate by how much was seen", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"exp4_all_hidden_objects_k{k}.png", dpi=130)
    plt.close(fig)
    rows = [{kk: (v if not isinstance(v, (np.floating, np.bool_)) else v.item()) for kk, v in o.items() if kk not in ("box", "surf", "extra")}
            for o in objs]
    (OUT / f"objects_k{k}.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"hidden objects: {len(hid)}  ours found {np.mean([o['found'] for o in hid]):.3f}  "
          f"control found {np.mean([o['found_B'] for o in hid]):.3f}")
    for lo, hi, name in bins:
        m = [o for o in hid if lo <= o["vis"] < hi]
        print(f"  {name}: n={len(m)} ours {np.mean([o['found'] for o in m]):.3f} "
              f"control {np.mean([o['found_B'] for o in m]):.3f}")
    ok0 = [o for o in hid if o["vis"] == 0]
    print(f"  0%-seen objects whose voxels any given frame saw: {sum(sum(o['seen_per_frame']) > 0 for o in ok0)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, probes, test = load()
    run = lambda n: a.exp in ("all", str(n))
    if run(1):
        exp1(model, probes, test)
        print("exp1 done", flush=True)
    if run(2):
        exp2(model, probes, test)
        print("exp2 done", flush=True)
    objs = hidden_objects(model, probes, test) if (run(3) or run(4)) else None
    if run(3):
        exp3(model, probes, test, objs=objs)
        print("exp3 done", flush=True)
    if run(4):
        exp4(model, probes, test, objs=objs)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
