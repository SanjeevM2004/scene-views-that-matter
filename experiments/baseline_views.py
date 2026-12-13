"""Per-baseline qualitative figures: each paper-recipe baseline (VGGT / CUT3R / Point3R retrained on our rooms with
its own recipe, models/faithful.py) next to ours, on the same first-k frames of the pool.

  11_frame_by_frame_<baseline>_<room>.png
      rows    : what the cameras saw | baseline (its own predicted cameras, Sim3-aligned) | baseline placed with the
                TRUE cameras | ours
      columns : 1, 2, 3, 5, 10, 20 frames. Own-camera row: hollow orange triangles = the baseline's predicted cameras
                (after alignment), filled = true cameras. Bottom: surface covered / unseen surface filled / precision.
  12_topdown_<baseline>_<room>.png  (k frames, default 10)
      top    : ground truth | baseline point cloud (own cameras) + predicted vs. true cameras | baseline point cloud
               placed with true cameras | our depth back-projected
      bottom : voxels + objects found for baseline (own cameras), baseline (true cameras), ours | summary
Scoring of the baselines exactly as in eval/sota_faithful.py (20% least confident points dropped, 10 cm voxels,
binary). VGGT with true cameras uses the ORACLE scale (upper bound); VGGT needs >= 2 frames with its own cameras.

  python experiments/baseline_views.py --rooms 48018381,47333937 --k 10
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval.probe import OccupancyProbe  # noqa: E402
from eval.sota_faithful import oracle_scale, true_pose_points  # noqa: E402
from eval.sota_vggt import sim3  # noqa: E402
from models import get_model  # noqa: E402
from models.faithful import FAITHFUL  # noqa: E402
from utils.faithful import Rooms, predict_points  # noqa: E402
from utils.object_eval import ALPHA, room_objects  # noqa: E402
from utils.paths import CHECKPOINTS  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import object_boxes_aligned, predict  # noqa: E402
from utils.voxels import pack_keys  # noqa: E402
from frame_by_frame import C_COMP, C_EMPTY, C_FA, C_MISS, C_SEEN, KS, cams  # noqa: E402
from topdown import C_HIT, SHELL, footprint, our_depth_points, plan_axes, world_up  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = Path(__file__).resolve().parent / "plots" / "main"
RUN = ROOT / "results" / "performance" / "dinov2_depth_fuse"
BASE = {"vggt": ("vggt_faithful", "VGGT", "#00a6a6", "#80d3d3"),
        "cut3r": ("cut3r_faithful", "CUT3R", "#e58e00", "#f5c77f"),
        "point3r": ("point3r_faithful", "Point3R", "#6a994e", "#b5cca6")}
C_OURS = "#d1495b"


# ------------------------------------------------------------------ predictions
def baseline_pred(model, rooms, rm, S, keys_X, vox):
    """-> dict own / true: P over room.X (bool) or None, world points, cameras (R, C) used to place them."""
    R, C, _ = rooms.cam[0]
    o = predict_points(model, rooms, 0, S)
    Rt, Ct = R[o["order"]], C[o["order"]]
    metric = model.name != "vggt_faithful"
    keep = o["conf"] >= np.quantile(o["conf"], 0.2)
    out = {"order": o["order"]}
    if len(S) >= 2 or metric:                                        # own cameras, one similarity transform
        if len(S) >= 2:
            Ra, s, t = sim3(o["R"], o["C"], Rt, Ct)
        else:
            Ra, s = Rt[0] @ o["R"][0].T, 1.0
            t = Ct[0] - Ra @ o["C"][0]
        w = s * o["pts"][keep] @ Ra.T + t
        Cp, Rp = s * o["C"] @ Ra.T + t, np.einsum("ij,kjl->kil", Ra, o["R"])
        err_c = float(np.linalg.norm(Cp - Ct, axis=1).mean())
        cosang = np.clip((np.einsum("kij,kij->k", Rp, Rt) - 1) / 2, -1, 1)
        err_r = float(np.degrees(np.arccos(cosang)).mean())
        out["own"] = dict(P=np.isin(keys_X, np.unique(pack_keys(np.floor(w / vox).astype(np.int64)))),
                          pts=w, fid=np.repeat(np.arange(len(S)), len(o["pts"]) // len(S))[keep],
                          Cp=Cp, Rp=Rp, err_c=err_c, err_r=err_r)
    else:
        out["own"] = None
    s_ = 1.0 if metric else oracle_scale(rm.pack, rooms, 0, o["order"])
    w = true_pose_points(o, Rt, Ct, s_)
    kc = o["cconf"].reshape(-1) >= np.quantile(o["cconf"], 0.2)
    out["true"] = dict(P=np.isin(keys_X, np.unique(pack_keys(np.floor(w / vox).astype(np.int64)))),
                       pts=w, fid=np.repeat(np.arange(len(S)), o["cam"].shape[1] * o["cam"].shape[2])[kc])
    return out


# ------------------------------------------------------------------ drawing helpers
class Plan:
    """Floor-plan projection of one room (floor and ceiling removed)."""

    def __init__(self, rm):
        self.up = world_up(rm)
        a1, a2 = plan_axes(self.up)
        self.P2 = lambda X: np.stack([X @ a1, X @ a2], 1)
        self.floor = np.percentile(rm.occ @ self.up, 1)
        self.bo, self.bf = self.band(rm.occ), self.band(rm.free)
        xy = self.P2(rm.occ[self.bo])
        self.lo, self.hi = xy.min(0) - 0.4, xy.max(0) + 0.4

    def band(self, X):
        h = X @ self.up
        return (h > self.floor + 0.10) & (h < self.floor + 2.0)

    def frame(self, a, title="", color="k", fs=17):
        a.set_aspect("equal"); a.set_xlim(self.lo[0], self.hi[0]); a.set_ylim(self.lo[1], self.hi[1])
        a.set_xticks([]); a.set_yticks([])
        a.set_title(title, fontsize=fs, weight="bold", color=color)
        for sp in a.spines.values():
            sp.set_color("#aaaaaa")


def pred_cams(a, Cp, Rp, P2, up, scale, color="#ff7f0e"):
    """Hollow triangles: predicted cameras (aligned to the room)."""
    for c3, R3 in zip(Cp, Rp):
        c = P2(c3[None])[0]
        fwd = R3[:, 2] - (R3[:, 2] @ up) * up
        g = P2(c3[None] + fwd[None] / max(np.linalg.norm(fwd), 1e-6) * scale)[0] - c
        side = np.array([-g[1], g[0]]) * 0.55
        a.fill([c[0], c[0] + g[0] + side[0], c[0] + g[0] - side[0]], [c[1], c[1] + g[1] + side[1], c[1] + g[1] - side[1]],
               fill=False, ec=color, lw=2.2, zorder=7)
        a.plot(*c, "o", mfc="none", mec=color, ms=7, mew=2, zorder=8)


def points_panel(a, pl, rm, pts, fid, k):
    xy = pl.P2(rm.occ[pl.bo]); a.scatter(xy[:, 0], xy[:, 1], s=4, c="#dcdcdc", lw=0)
    keep = pl.band(pts)
    p, f = pts[keep], fid[keep]
    if len(p) > 25000:
        i = np.random.default_rng(0).choice(len(p), 25000, replace=False)
        p, f = p[i], f[i]
    xy = pl.P2(p)
    a.scatter(xy[:, 0], xy[:, 1], s=5, c=f, cmap="tab10", vmin=0, vmax=max(k - 1, 9), lw=0, alpha=0.7)


def voxel_panel(a, pl, rm, P, seen, seen_free, info, objs, boxes, probs, t):
    """Voxels from above + objects found (rule of experiments/topdown.py). -> (found, evaluated, fill, real)."""
    n_occ = len(rm.occ)
    occ, free = rm.occ, rm.free
    xy = pl.P2(occ[pl.bo & seen]); a.scatter(xy[:, 0], xy[:, 1], s=4, c=C_SEEN if False else "#cfcfcf", lw=0)
    hid = pl.bo & ~seen
    xy = pl.P2(occ[hid & ~P[:n_occ]]); a.scatter(xy[:, 0], xy[:, 1], s=6, c=C_MISS, lw=0, alpha=0.6)
    xy = pl.P2(occ[hid & P[:n_occ]]); a.scatter(xy[:, 0], xy[:, 1], s=9, c=C_HIT, lw=0)
    fa = pl.bf & ~seen_free & P[n_occ:]
    xy = pl.P2(free[fa]); a.scatter(xy[:, 0], xy[:, 1], s=9, c=C_FA, marker="x", lw=0.7)
    nf = n_ev = 0
    for i, vis, s_u, near in info:
        if vis >= ALPHA or len(s_u) < 10:
            footprint(a, boxes[i], pl.P2, color="#9a9a9a", lw=1.2)
            continue
        n_ev += 1
        pin = float(probs[s_u].mean())
        pout = float(probs[n_occ + near].mean()) if len(near) else 0.0
        ok = pin >= t and pout < t
        nf += ok
        ctr = footprint(a, boxes[i], pl.P2, color="#00b050" if ok else "#e0002a", lw=3 if ok else 2.2,
                        ls="-" if ok else "--")
        a.text(*ctr, f"{objs[i]['label']}\n{pin:.2f}/{pout:.2f}", fontsize=10, ha="center", va="center",
               weight="bold", color="white", bbox=dict(fc="#00a152" if ok else "#c4001d", ec="none", alpha=0.85, pad=1))
    fill = (hid & P[:n_occ]).sum() / max(hid.sum(), 1)
    real = (hid & P[:n_occ]).sum() / max((hid & P[:n_occ]).sum() + fa.sum(), 1)
    return nf, n_ev, fill, real


def true_cams(a, rm, S, P2, up, scale):
    for f in S:
        c = P2(rm.C[f].cpu().numpy()[None])[0]
        fwd = rm.R[f].cpu().numpy()[:, 2]
        fwd = fwd - (fwd @ up) * up
        g = P2(rm.C[f].cpu().numpy()[None] + fwd[None] / max(np.linalg.norm(fwd), 1e-6) * scale)[0] - c
        side = np.array([-g[1], g[0]]) * 0.55
        a.fill([c[0], c[0] + g[0] + side[0], c[0] + g[0] - side[0]], [c[1], c[1] + g[1] + side[1], c[1] + g[1] - side[1]],
               color="#1f3b73", alpha=0.35, lw=0, zorder=5)
        a.plot(*c, "o", color="#1f3b73", ms=5, zorder=6)


# ------------------------------------------------------------------ figures
@torch.no_grad()
def frame_by_frame(vid, key, model, ours, probe, rm, rooms, keys_X, vox):
    fname, short, c_own, c_true = BASE[key]
    rows = (("cams", "What the cameras saw\n(geometry only)", "#1f3b73"),
            ("own", f"{short}, paper recipe\n(its own cameras)", c_own),
            ("true", f"{short}, paper recipe\nplaced with TRUE cameras" + ("\n+ true scale" if key == "vggt" else ""),
             c_true),
            ("ours", "Ours", C_OURS))
    pl = Plan(rm)
    n_occ, n_free = len(rm.occ), len(rm.free)
    xo, xf = pl.P2(rm.occ[pl.bo]), pl.P2(rm.free[pl.bf])
    ij_o, ij_f = np.floor(xo / vox).astype(int), np.floor(xf / vox).astype(int)
    cells, inv = np.unique(np.r_[ij_o, ij_f], axis=0, return_inverse=True)
    inv = inv.ravel()
    cell_o, cell_f = inv[:len(ij_o)], inv[len(ij_o):]
    centres = (cells + 0.5) * vox

    def draw_cells(a, po, pf, sb):
        n = len(cells)
        ns = np.bincount(cell_o, minlength=n); nsp = np.bincount(cell_o, weights=po, minlength=n)
        nss = np.bincount(cell_o, weights=sb, minlength=n)
        nf = np.bincount(cell_f, minlength=n); nfp = np.bincount(cell_f, weights=pf, minlength=n)
        has = ns > 0
        hit = has & (nsp >= 0.5 * ns)
        cat = {C_SEEN: hit & (nss >= 0.5 * ns), C_COMP: hit & (nss < 0.5 * ns), C_MISS: has & ~hit,
               C_FA: ~has & (nf > 0) & (nfp >= 0.5 * np.maximum(nf, 1)), C_EMPTY: ~has & (nf > 0) & (nfp < 0.5 * nf)}
        for col_, msk in cat.items():
            a.scatter(centres[msk, 0], centres[msk, 1], s=9, c=col_, marker="s", lw=0)

    scale = 0.07 * max(pl.hi - pl.lo)
    stats = {r[0]: {"cov": [], "comp": [], "prec": []} for r in rows}
    fig = plt.figure(figsize=(5.2 * len(KS) + 3.2, 5.0 * len(rows) + 6.5))
    gs = fig.add_gridspec(len(rows) + 1, len(KS) + 1, width_ratios=[0.6] + [1] * len(KS),
                          height_ratios=[1] * len(rows) + [1.15], hspace=0.30, wspace=0.05, top=0.91, bottom=0.14)
    for r, (_, label, colr) in enumerate(rows):
        a = fig.add_subplot(gs[r, 0]); a.axis("off")
        a.text(0.95, 0.5, label, ha="right", va="center", fontsize=18, weight="bold", color=colr)
    for c, k in enumerate(KS):
        S = np.arange(k)
        cs, _ = rm.observed_counts(S)
        seen = cs > 0
        bp = baseline_pred(model, rooms, rm, S, keys_X, vox)
        res = predict(rm, ours, probe, S)
        preds = {"cams": np.r_[seen, np.zeros(n_free, bool)], "ours": res["P"],
                 "own": bp["own"]["P"] if bp["own"] else None, "true": bp["true"]["P"]}
        del res
        for r, (key_, label, colr) in enumerate(rows):
            a = fig.add_subplot(gs[r, c + 1])
            pl.frame(a, fs=12)
            if r == 0:
                a.set_title(f"{k} frame{'s' if k > 1 else ''} given", fontsize=19, weight="bold", pad=34)
            P = preds[key_]
            if P is None:
                a.text(0.5, 0.5, "needs at least\n2 frames", transform=a.transAxes, ha="center", va="center",
                       fontsize=15, color="#777777")
                for v in stats[key_].values():
                    v.append(np.nan)
                continue
            po, pf = P[:n_occ][pl.bo], P[n_occ:][pl.bf]
            sb = seen[pl.bo]
            draw_cells(a, po, pf, sb)
            cams(a, rm, S, pl.P2, pl.up, scale)
            extra = ""
            if key_ == "own":
                pred_cams(a, bp["own"]["Cp"], bp["own"]["Rp"], pl.P2, pl.up, scale)
                if k >= 2:
                    extra = f"\ncamera error {bp['own']['err_c']:.2f} m, {bp['own']['err_r']:.0f} deg"
            cov = po.mean()
            comp = (po & ~sb).sum() / max((~sb).sum(), 1)
            prec = po.sum() / max(po.sum() + pf.sum(), 1)
            stats[key_]["cov"].append(cov); stats[key_]["comp"].append(comp); stats[key_]["prec"].append(prec)
            if r > 0:
                a.set_title(f"covered {cov:.0%} (unseen part {comp:.0%})\n{prec:.0%} of predicted surface is real"
                            + extra, fontsize=12, color=colr)
    for j, (sk, title, rws) in enumerate((("cov", "Surface covered (all room surface)", rows),
                                          ("comp", "Unseen surface filled in (completion)", rows[1:]),
                                          ("prec", "Predicted surface that is real (precision)", rows[1:]))):
        a = fig.add_subplot(gs[-1, 1 + 2 * j:3 + 2 * j])
        for key_, label, colr in rws:
            a.plot(KS, stats[key_][sk], "o-", color=colr, lw=3, ms=7)
        a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.set_ylim(0, 1)
        a.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.set_xlabel("frames given"); a.set_title(title, fontsize=16)
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    sq = dict(marker="s", ls="", ms=14)
    handles = [Line2D([], [], color=C_SEEN, label="surface a camera saw,\npredicted as surface", **sq),
               Line2D([], [], color=C_COMP, label="surface NO camera saw,\npredicted (completion)", **sq),
               Line2D([], [], color=C_MISS, label="surface predicted\nas empty (missed)", **sq),
               Line2D([], [], color=C_FA, label="empty space predicted\nas surface (noise)", **sq),
               Line2D([], [], color="#cfcfcf", label="empty space,\ncorrectly empty", **sq),
               Line2D([], [], marker="^", ls="", color="#1f3b73", alpha=0.5, ms=15, label="true camera"),
               Line2D([], [], marker="^", ls="", color="#e0002a", alpha=0.7, ms=15, label="camera added\nin this column"),
               Line2D([], [], marker="^", ls="", mfc="none", mec="#ff7f0e", mew=2, ms=15,
                      label=f"{short}'s predicted\ncamera (aligned)")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=8, fontsize=14,
                     title="Map colours (each square = a 10 cm column of the room, floor to 2 m)", title_fontsize=16)
    fig.add_artist(leg)
    fig.legend(handles=[Line2D([], [], color=colr, lw=4, label=label.replace("\n", " ")) for _, label, colr in rows],
               loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=4, fontsize=14, title="Curves", title_fontsize=15)
    fig.suptitle(f"Room {vid} from above: {short} (trained with its paper recipe) vs. ours as cameras are added\n"
                 "same first-k frames for every row; floor and ceiling removed", fontsize=23, weight="bold", y=0.985)
    fig.savefig(OUT / f"11_frame_by_frame_{key}_{vid}.png", dpi=75, bbox_inches="tight")
    plt.close(fig)
    print(f"  {vid} {key}: frame-by-frame done", flush=True)
    return stats


@torch.no_grad()
def topdown(vid, key, k, model, ours, probe, rm, rooms, keys_X, vox, thr_ours):
    fname, short, c_own, c_true = BASE[key]
    S = np.arange(k)
    pl = Plan(rm)
    objs, boxes = room_objects(rm), object_boxes_aligned(rm)
    n_occ = len(rm.occ)
    cs, cf = rm.observed_counts(S)
    seen, seen_free = cs > 0, cf > 0
    hid_free = np.flatnonzero(~seen_free)
    info = []
    for i, (o, b) in enumerate(zip(objs, boxes)):
        vis = seen[o["surf"]].sum() / (len(o["surf"]) + len(o["extra"]))
        s_u = o["surf"][~seen[o["surf"]]]
        c, R, h = (np.array(b[x]) for x in ("centroid", "R", "half"))
        info.append((i, vis, s_u, hid_free[(np.abs((rm.free[hid_free] - c) @ R) <= h + SHELL).all(1)]))
    bp = baseline_pred(model, rooms, rm, S, keys_X, vox)
    res = predict(rm, ours, probe, S)
    fig, axs = plt.subplots(2, 4, figsize=(38, 19))
    scale = 0.6
    # ground truth
    a = axs[0, 0]
    xy = pl.P2(rm.occ[pl.bo & seen]); a.scatter(xy[:, 0], xy[:, 1], s=5, c="#8a8a8a", lw=0, label="surface the frames saw")
    xy = pl.P2(rm.occ[pl.bo & ~seen]); a.scatter(xy[:, 0], xy[:, 1], s=7, c=C_MISS, lw=0, label="surface NOT seen")
    for i, vis, s_u, near in info:
        ctr = footprint(a, boxes[i], pl.P2, color="k", lw=1.6)
        a.text(*ctr, f"{objs[i]['label']}\n{vis:.0%} seen", fontsize=10.5, ha="center", va="center", weight="bold",
               bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    true_cams(a, rm, S, pl.P2, pl.up, scale)
    pl.frame(a, f"Ground truth: what the {k} given cameras saw\n(labels: share of each object seen)")
    a.legend(loc="lower left", fontsize=13, markerscale=3)
    # baseline point clouds
    a = axs[0, 1]
    if bp["own"]:
        points_panel(a, pl, rm, bp["own"]["pts"], bp["own"]["fid"], k)
        true_cams(a, rm, S, pl.P2, pl.up, scale)
        pred_cams(a, bp["own"]["Cp"], bp["own"]["Rp"], pl.P2, pl.up, scale)
        t_own = (f"{short}: its 3D points + its cameras (orange, hollow)\nvs. true cameras (blue); one alignment "
                 f"to the room\ncamera error {bp['own']['err_c']:.2f} m, {bp['own']['err_r']:.0f} deg")
    else:
        t_own = f"{short}: needs at least 2 frames"
    pl.frame(a, t_own, c_own)
    a = axs[0, 2]
    points_panel(a, pl, rm, bp["true"]["pts"], bp["true"]["fid"], k)
    true_cams(a, rm, S, pl.P2, pl.up, scale)
    pl.frame(a, f"{short}: its per-frame geometry placed with the\nTRUE cameras" +
             (" and the true scale (upper bound)" if key == "vggt" else " (metric, no rescaling)") +
             "\ncolour = frame, grey = true surface", c_true)
    a = axs[0, 3]
    xy = pl.P2(rm.occ[pl.bo]); a.scatter(xy[:, 0], xy[:, 1], s=4, c="#d9d9d9", lw=0)
    pts, fid = our_depth_points(rm, res["rep"], S)
    keep = pl.band(pts)
    xy = pl.P2(pts[keep])
    a.scatter(xy[:, 0], xy[:, 1], s=14, c=fid[keep], cmap="tab10", vmin=0, vmax=max(k - 1, 9), lw=0, alpha=0.85)
    true_cams(a, rm, S, pl.P2, pl.up, scale)
    pl.frame(a, "Ours: depth estimated from the images\n(one dot per image patch, colour = frame;\nours is GIVEN the true cameras)",
             C_OURS)
    # voxels + objects
    summary = []
    panels = [("own", f"{short}, paper recipe (own cameras)", c_own), ("true", f"{short}, paper recipe (true cameras)", c_true),
              ("ours", f"Ours (t = {thr_ours:.2f})", C_OURS)]
    for a, (m, title, colr) in zip(axs[1, :3], panels):
        if m == "ours":
            probs, t = res["p"], thr_ours
        elif bp[m] is None:
            pl.frame(a, f"{title}\nneeds at least 2 frames", colr)
            summary.append((title, None))
            continue
        else:
            probs, t = bp[m]["P"].astype(float), 0.5
        nf, n_ev, fill, real = voxel_panel(a, pl, rm, probs >= t, seen, seen_free, info, objs, boxes, probs, t)
        true_cams(a, rm, S, pl.P2, pl.up, scale)
        pl.frame(a, f"{title}\nfound {nf} of {n_ev} hidden objects\nfills {fill:.0%} of unseen surface, "
                    f"{real:.0%} of the fill is real", colr)
        summary.append((title, (nf, n_ev, fill, real)))
    a = axs[1, 3]; a.axis("off")
    lines = [f"{k} given frames, room {vid}", ""]
    for title, v in summary:
        lines.append(title)
        lines.append("   needs >= 2 frames" if v is None else
                     f"   objects found {v[0]}/{v[1]}   fill {v[2]:.0%}   real {v[3]:.0%}")
    if bp["own"]:
        lines += ["", f"{short} camera error (after alignment):",
                  f"   {bp['own']['err_c']:.2f} m position, {bp['own']['err_r']:.0f} deg rotation"]
    lines += ["", "Inputs: ours gets the frames + TRUE cameras;", f"{short} gets only the frames (as in its paper).",
              "Scored only where the frames did not look."]
    a.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=17, family="monospace", transform=a.transAxes)
    fig.text(0.5, 0.03, "Seen from above, floor and ceiling removed.  grey = surface the given cameras saw   teal = unseen "
             "surface predicted   orange = unseen surface missed   magenta x = empty space predicted as surface.\n"
             "Boxes: object footprints, label = in / out (mean prob. on the object's unseen surface / on unseen empty "
             "space around it). Green = found (in >= t, out < t), red = missed, grey = mostly seen already.",
             ha="center", fontsize=15)
    fig.suptitle(f"Room {vid} from above, {k} given frames: {short} (paper recipe) vs. ours", fontsize=25, weight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / f"12_topdown_{key}_{vid}.png", dpi=75)
    plt.close(fig)
    print(f"  {vid} {key}: topdown done " + " | ".join(f"{t}: {v}" for t, v in summary), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rooms", default="48018381,47333937")
    ap.add_argument("--baselines", default="vggt,cut3r,point3r")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--only", choices=("both", "frames", "topdown"), default="both")
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    ours = get_model("dinov2_depth_fuse").cuda().eval()
    probe = OccupancyProbe(ours.out_dim + ours.query_dim, 128).cuda()
    probe.load_state_dict(torch.load(RUN / "probe_R.pt", map_location="cuda"))
    probe.eval()
    tj = ROOT / "results" / "fair_eval" / "tuned.json"
    tuned = json.loads(tj.read_text())["thresholds"].get(str(a.k), {}) if tj.exists() else {}
    thr_ours = float(tuned.get("ours", probe.threshold.item()))
    for vid in a.rooms.split(","):
        rm = Room(PACKS / vid, "cuda", ours.token_cache)
        rooms = Rooms([PACKS / vid], depth=False)
        vox = float(np.load(rm.pack / "pack.npz")["voxel"])
        keys_X = pack_keys(np.floor(rm.X.cpu().numpy() / vox).astype(np.int64))
        for key in a.baselines.split(","):
            fname = BASE[key][0]
            model = FAITHFUL[fname]().cuda().eval()
            model.load_state_dict(torch.load(CHECKPOINTS / fname / "model.pt", map_location="cuda",
                                             weights_only=False)["model"])
            if a.only in ("both", "frames"):
                frame_by_frame(vid, key, model, ours, probe, rm, rooms, keys_X, vox)
            if a.only in ("both", "topdown"):
                topdown(vid, key, a.k, model, ours, probe, rm, rooms, keys_X, vox, thr_ours)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        del rm
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
