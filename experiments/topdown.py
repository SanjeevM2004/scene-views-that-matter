"""Floor-plan view: every voxel at its real position seen from above, the given cameras, the objects, and what each
method predicts in the space the cameras did not see.

Panels: ground truth | ours: depth estimated from the images, back-projected | VGGT-1B | VGGT-style trained | control | ours
All methods get the SAME k frames (the first k of the pool, because the VGGT-1B cache exists for those; see README).
Thresholds: tuned on training rooms (results/fair_eval/tuned.json); VGGT-1B is binary.
Object rule (whole room): in = mean prob. on the object's surface the given frames did not see, out = mean prob. on unseen
empty space inside / within 30 cm of its box; found = in >= t and out < t.

  python experiments/topdown.py --rooms 47333937,48018381 --k 10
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
import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.object_eval import ALPHA, room_objects  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import box_corners, expected_depth, object_boxes_aligned, predict, upright_k  # noqa: E402
from what_we_can_do import COL, NAME, PACKS, load_models, vggt_pred  # noqa: E402

OUT = Path(__file__).resolve().parent / "plots" / "main"
SHELL = 0.30
C_SEEN, C_HIT, C_MISS, C_FA = "#cfcfcf", "#13a89e", "#ff9f1c", "#ff2bd6"


def world_up(rm) -> np.ndarray:
    """Gravity 'up' in world coordinates: the upright image's up direction, averaged over the pool cameras."""
    k = upright_k(rm)
    M = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    d = np.linalg.matrix_power(M, -k % 4) @ np.array([0, -1.0, 0])     # image-up in the sensor camera frame
    up = (rm.R.cpu().numpy() @ d).mean(0)
    return up / np.linalg.norm(up)


def plan_axes(up):
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(up, a)


def our_depth_points(rm, rep, S):
    """Expected depth of every patch of the given frames -> world points (one per patch), frame index per point."""
    d = expected_depth(rep["depth"].float().cpu().numpy())            # (k, Gh, Gw) metres
    k, Gh, Gw = d.shape
    from PIL import Image
    W, H = Image.open(rm.pack / "rgb" / str(rm.names[0])).size
    pts, fid = [], []
    for j, f in enumerate(S):
        fx, fy, cx, cy = rm.intr[f].cpu().numpy()
        u = (np.arange(Gw) + 0.5) * W / Gw
        v = (np.arange(Gh) + 0.5) * H / Gh
        uu, vv = np.meshgrid(u, v)
        z = d[j]
        q = np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], -1).reshape(-1, 3)
        pts.append(rm.C[f].cpu().numpy() + q @ rm.R[f].cpu().numpy().T)
        fid.append(np.full(len(q), j))
    return np.concatenate(pts), np.concatenate(fid)


def draw_cams(a, rm, S, P2, up):
    for f in S:
        c = P2(rm.C[f].cpu().numpy()[None])[0]
        fwd = rm.R[f].cpu().numpy()[:, 2]
        fwd = fwd - (fwd @ up) * up
        g = P2(rm.C[f].cpu().numpy()[None] + fwd[None] / max(np.linalg.norm(fwd), 1e-6) * 0.6)[0] - c
        side = np.array([-g[1], g[0]]) * 0.55
        a.fill([c[0], c[0] + g[0] + side[0], c[0] + g[0] - side[0]], [c[1], c[1] + g[1] + side[1], c[1] + g[1] - side[1]],
               color="#1f3b73", alpha=0.35, lw=0)
        a.plot(*c, "o", color="#1f3b73", ms=5)


def footprint(a, b, P2, **kw):
    cs = P2(box_corners(b))
    from scipy.spatial import ConvexHull
    h = ConvexHull(cs)
    v = cs[np.r_[h.vertices, h.vertices[0]]]
    a.plot(v[:, 0], v[:, 1], **kw)
    return cs.mean(0)


def scene(vid, k, models, probes, tuned):
    rm = Room(PACKS / vid, "cuda", models["ours"].token_cache)
    S = np.arange(k)
    objs, boxes = room_objects(rm), object_boxes_aligned(rm)
    n_occ = len(rm.occ)
    occ, free = rm.occ, rm.free
    cs, cf = rm.observed_counts(S)
    seen, seen_free = cs > 0, cf > 0
    up = world_up(rm)
    ax1, ax2 = plan_axes(up)
    P2 = lambda X: np.stack([X @ ax1, X @ ax2], 1)
    h_occ = occ @ up
    floor = np.percentile(h_occ, 1)
    band = lambda X: ((X @ up) > floor + 0.10) & ((X @ up) < floor + 2.0)     # drop floor and ceiling
    bo, bf = band(occ), band(free)
    res = {"ours": predict(rm, models["ours"], probes["R"], S),
           "trained": predict(rm, models["trained"], probes["T"], S),
           "control": predict(rm, None, probes["B"], S)}
    rep = res["ours"]["rep"]
    probs = {m: r["p"] for m, r in res.items()}
    thr = {m: float(tuned.get(m, res[m]["thr"])) for m in res}
    P_v, _ = vggt_pred(rm, k)
    probs["vggt"], thr["vggt"] = P_v.astype(float), 0.5
    # objects: hidden surface / nearby unseen empty space
    hid_free = np.flatnonzero(~seen_free)
    info = []
    for i, (o, b) in enumerate(zip(objs, boxes)):
        vis = seen[o["surf"]].sum() / (len(o["surf"]) + len(o["extra"]))
        s_u = o["surf"][~seen[o["surf"]]]
        c, R, h = (np.array(b[x]) for x in ("centroid", "R", "half"))
        near = hid_free[(np.abs((free[hid_free] - c) @ R) <= h + SHELL).all(1)]
        info.append((i, vis, s_u, near))
    fig, axs = plt.subplots(2, 3, figsize=(30, 19))
    allxy = P2(occ[bo])
    lo, hi = allxy.min(0) - 0.4, allxy.max(0) + 0.4

    def base(a, title, color="k"):
        a.set_aspect("equal")
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
        a.set_xticks([]); a.set_yticks([])
        a.set_title(title, fontsize=19, weight="bold", color=color)
        for sp in a.spines.values():
            sp.set_color("#999999")

    # 1 ground truth
    a = axs[0, 0]
    xy = P2(occ[bo & seen]); a.scatter(xy[:, 0], xy[:, 1], s=5, c="#8a8a8a", lw=0, label="surface the frames saw")
    xy = P2(occ[bo & ~seen]); a.scatter(xy[:, 0], xy[:, 1], s=7, c=C_MISS, lw=0, label="surface the frames did NOT see")
    for i, vis, s_u, near in info:
        ctr = footprint(a, boxes[i], P2, color="k", lw=1.6)
        a.text(*ctr, f"{objs[i]['label']}\n{vis:.0%} seen", fontsize=11, ha="center", va="center", weight="bold",
               bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    draw_cams(a, rm, S, P2, up)
    base(a, f"Ground truth\nwhat the {k} given cameras (blue) saw\n(labels: share of each object seen)")
    a.legend(loc="lower left", fontsize=13, markerscale=3)
    # 2 our depth, back-projected
    a = axs[0, 1]
    xy = P2(occ[bo]); a.scatter(xy[:, 0], xy[:, 1], s=4, c="#d9d9d9", lw=0)
    pts, fid = our_depth_points(rm, rep, S)
    keep = band(pts)
    xy = P2(pts[keep])
    a.scatter(xy[:, 0], xy[:, 1], s=14, c=fid[keep], cmap="tab10", vmin=0, vmax=9, lw=0, alpha=0.85)
    draw_cams(a, rm, S, P2, up)
    base(a, "Ours: depth estimated from the images only\none dot per image patch, colour = camera\ngrey = true surface",
         COL["ours"])
    # 3-6 methods
    for a, m in zip((axs[0, 2], axs[1, 0], axs[1, 1], axs[1, 2]), ("vggt", "trained", "control", "ours")):
        t = thr[m]
        P = probs[m] >= t
        xy = P2(occ[bo & seen]); a.scatter(xy[:, 0], xy[:, 1], s=4, c=C_SEEN, lw=0)
        hid = bo & ~seen
        xy = P2(occ[hid & ~P[:n_occ]]); a.scatter(xy[:, 0], xy[:, 1], s=6, c=C_MISS, lw=0, alpha=0.6)
        xy = P2(occ[hid & P[:n_occ]]); a.scatter(xy[:, 0], xy[:, 1], s=9, c=C_HIT, lw=0)
        fa = bf & ~seen_free & P[n_occ:]
        xy = P2(free[fa]); a.scatter(xy[:, 0], xy[:, 1], s=9, c=C_FA, marker="x", lw=0.7)
        nf = n_ev = 0
        for i, vis, s_u, near in info:
            if vis >= ALPHA or len(s_u) < 10:
                footprint(a, boxes[i], P2, color="#9a9a9a", lw=1.2)
                continue
            n_ev += 1
            pin = float(probs[m][s_u].mean())
            pout = float(probs[m][n_occ + near].mean()) if len(near) else 0.0
            ok = pin >= t and pout < t
            nf += ok
            ctr = footprint(a, boxes[i], P2, color="#00b050" if ok else "#e0002a", lw=3 if ok else 2.2,
                            ls="-" if ok else "--")
            a.text(*ctr, f"{objs[i]['label']}\n{pin:.2f}/{pout:.2f}", fontsize=10.5, ha="center", va="center",
                   weight="bold", color="white", bbox=dict(fc="#00a152" if ok else "#c4001d", ec="none", alpha=0.85, pad=1))
        draw_cams(a, rm, S, P2, up)
        hidden_hit = (hid & P[:n_occ]).sum() / max(hid.sum(), 1)
        real = (hid & P[:n_occ]).sum() / max((hid & P[:n_occ]).sum() + fa.sum(), 1)
        base(a, f"{NAME[m]}  (t = {t:.2f})\nfound {nf} of {n_ev} objects\nfills {hidden_hit:.0%} of unseen surface, "
                f"{real:.0%} of the fill is real", COL[m] if m != "control" else "#555555")
    fig.text(0.5, 0.035, "Seen from above, floor and ceiling removed. grey = surface the given cameras saw (input).  "
             "teal = unseen surface predicted correctly   orange = unseen surface missed   magenta x = empty space "
             "predicted as surface.\nBoxes = object footprints; label = in / out (mean probability on the object's "
             "unseen surface / on unseen empty space around it). Green = found (in >= t and out < t), red = missed, "
             "grey = mostly seen already.", ha="center", fontsize=15)
    fig.suptitle(f"Room {vid} from above: {k} given frames (same frames for every method)", fontsize=24, weight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / f"8_topdown_{vid}.png", dpi=85)
    plt.close(fig)
    print(f"{vid}: done")
    del rm
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default="47333937,48018381")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    tj = ROOT / "results" / "fair_eval" / "tuned.json"
    tuned = json.loads(tj.read_text())["thresholds"].get(str(a.k), {}) if tj.exists() else {}
    models, probes = load_models()
    with torch.no_grad():
        for vid in a.rooms.split(","):
            scene(vid, a.k, models, probes, tuned)


if __name__ == "__main__":
    main()
