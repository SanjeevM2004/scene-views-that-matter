"""Qualitative demo figures (no performance curves) for the project presentation.

  Figure 1  depth distillation on real frames:
            RGB | sensor depth (LiDAR, training only) | depth autoencoder (teacher) reconstruction from z*
            | our model's depth from RGB + pose only (student embedding z_hat -> frozen teacher decoder)
  Figure 2  hidden objects: with only k views, which objects did the probe find that the k views did not see?
            top-down room map (seen surface / predicted surface / objects) + the hidden object shown in a
            held-out frame the model never got, with the predicted voxels projected into it.

  python analysis/demo_figures.py --scan                       # list hidden-but-found objects in test rooms
  python analysis/demo_figures.py --vid 47334240 --k 5         # make both figures for one room
Output: results/demo/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from eval.probe import OccupancyProbe, probe_logits  # noqa: E402
from models import get_model  # noqa: E402
from models.depth_teacher import DepthTeacher  # noqa: E402
from utils.arkit import ROT_K  # noqa: E402
from utils.depth import BINS, sensor_depth  # noqa: E402
from utils.object_eval import ALPHA, PREC, room_objects  # noqa: E402
from utils.paths import CHECKPOINTS  # noqa: E402
from utils.room import Room  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = ROOT / "results" / "demo"
MODEL = "dinov2_depth_fuse"
RUN = ROOT / "results" / "performance" / MODEL
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VMAX = 5.0


def load():
    model = get_model(MODEL).to(DEV).eval()
    rep_dim = model.out_dim + getattr(model, "query_dim", 0)
    probe = OccupancyProbe(rep_dim, 128).to(DEV)
    probe.load_state_dict(torch.load(RUN / "probe_R.pt", map_location=DEV))
    probe.eval()
    teacher = DepthTeacher()
    teacher.load_state_dict(torch.load(CHECKPOINTS / "depth_teacher" / "model.pt", map_location="cpu")["model"])
    return model, probe, teacher.eval()


def expected_depth(prob: np.ndarray) -> np.ndarray:
    """(..., 32, Gh, Gw) bin probabilities -> (..., Gh, Gw) metres (mean in log depth)."""
    return np.exp((prob * np.log(BINS)[:, None, None]).sum(-3))


def rgb(room: Room, i: int) -> np.ndarray:
    return np.asarray(Image.open(room.pack / "rgb" / str(room.names[i])))


@torch.no_grad()
def run_room(room: Room, model, probe, k: int):
    S = np.arange(k)
    views = room.views(S)
    rep = model(views)
    p = torch.sigmoid(probe_logits(probe, rep, views, room.X)).cpu().numpy()
    objs = room_objects(room)
    pe = torch.sigmoid(probe_logits(probe, rep, views, room._extra_X)).cpu().numpy() if len(room._extra_X) \
        else np.zeros(0)
    t = probe.threshold.item()
    P, PE = p > t, pe > t
    cs, _ = room.observed_counts(S)
    seen = cs > 0
    n_occ = len(room.occ)
    per = []
    for o in objs:
        s, e, z = o["surf"], o["extra"], o["zone"]
        total = len(s) + len(e)
        pos, neg = z[z < n_occ], z[z >= n_occ]
        tp, fp = P[pos].sum(), P[neg].sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        cov = (P[s].sum() + PE[e].sum()) / total
        vis = seen[s].sum() / total
        per.append(dict(label=o["label"], cov=cov, prec=prec, vis=vis, found=cov >= ALPHA and prec >= PREC,
                        surf=s, extra=e))
    return dict(views=views, rep=rep, p=p, P=P, PE=PE, seen=seen, objs=per)


# ---------------------------------------------------------------- figure 1: depth distillation
@torch.no_grad()
def fig_depth(room: Room, model, teacher, frames: list[int], path: Path):
    rot = ROT_K.get(room.meta.get("sky_direction", "Up"), 0)
    sd = sensor_depth(room.pack)
    zt = teacher.encode(torch.from_numpy(sd[frames]).float())                         # z* from sensor depth
    tprob = F.softmax(teacher.decode(zt.permute(0, 2, 3, 1)), -1).permute(0, 3, 1, 2).numpy()
    rep = model(room.views(np.array(frames)))
    sprob = rep["depth"].cpu().numpy()
    cols = ["RGB input", "LiDAR depth\n(training only)", "teacher autoencoder\ndepth -> z* -> depth",
            "ours, from RGB + pose\nz_hat -> frozen decoder"]
    fig, ax = plt.subplots(len(frames), 4, figsize=(13, 3.0 * len(frames) + 0.6), squeeze=False)
    for r, f in enumerate(frames):
        dt, ds = expected_depth(tprob[r]), expected_depth(sprob[r])
        valid = sd[f] > 0
        H, W = sd[f].shape
        up = lambda d: np.asarray(Image.fromarray(d.astype(np.float32)).resize((W, H), Image.NEAREST))
        err = np.abs(up(ds) - sd[f])[valid].mean()
        imgs = [rgb(room, f), np.where(valid, sd[f], np.nan), up(dt), up(ds)]
        for c, im in enumerate(imgs):
            a = ax[r, c]
            if c == 0:
                a.imshow(np.rot90(im, rot))
            else:
                h = a.imshow(np.rot90(im, rot), cmap="turbo", vmin=0.3, vmax=VMAX)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(cols[c], fontsize=10)
        ax[r, 3].text(0.02, 0.03, f"mean error {err:.2f} m", transform=ax[r, 3].transAxes, fontsize=9,
                      color="white", bbox=dict(facecolor="black", alpha=0.6, lw=0))
    cb = fig.colorbar(h, ax=ax[:, 1:].ravel().tolist(), shrink=0.8, pad=0.01)
    cb.set_label("depth (m)")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: hidden objects
def box_corners(b):
    c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
    s = np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)], float)
    return c + (s * h) @ R.T


def project(room: Room, i: int, X: np.ndarray):
    R, C, (fx, fy, cx, cy) = room.R[i].cpu().numpy(), room.C[i].cpu().numpy(), room.intr[i].cpu().numpy()
    q = (X - C) @ R
    z = q[:, 2]
    return np.stack([fx * q[:, 0] / np.maximum(z, 1e-3) + cx, fy * q[:, 1] / np.maximum(z, 1e-3) + cy], 1), z


def rot_uv(uv, W, H, k):
    """pixel coords in sensor orientation -> coords after np.rot90(image, k)."""
    u, v = uv[:, 0], uv[:, 1]
    for _ in range(k % 4):
        u, v, W, H = v, W - 1 - u, H, W
    return np.stack([u, v], 1)


def fig_hidden(room: Room, res: dict, k: int, path: Path, focus: list[int] | None = None):
    from utils.object_eval import object_boxes
    boxes = [b for b in object_boxes(room.pack)]
    objs = res["objs"]
    labels_kept = objs                                         # aligned with room_objects order
    occ = room.occ
    n_occ = len(occ)
    P, seen = res["P"][:n_occ], res["seen"]
    E = room._extra_X.cpu().numpy()
    hidden = [i for i, o in enumerate(objs) if o["vis"] < ALPHA]
    if focus is None:
        focus = [i for i in hidden if objs[i]["found"]][:2]
    zmax = np.percentile(occ[:, 2], 85)                        # cut the ceiling for a top-down view
    keep = occ[:, 2] < zmax
    fig = plt.figure(figsize=(15, 5.2))
    gs = fig.add_gridspec(1, 3 + len(focus), width_ratios=[1, 1, 1] + [0.9] * len(focus))
    titles = [f"seen by the {k} views", "ours + probe: predicted surface\n(pink = false alarm)",
              "ground truth (full scan)"]
    masks = [seen & keep, P & keep, keep]
    cam = room.C[:k].cpu().numpy()
    for c in range(3):
        a = fig.add_subplot(gs[0, c])
        a.scatter(occ[keep, 0], occ[keep, 1], s=1, c="#dddddd")
        m = masks[c]
        col = ["#2a7de1", "#e1572a", "#555555"][c]
        a.scatter(occ[m, 0], occ[m, 1], s=1.5, c=col)
        if c == 1:
            fr = room.free
            fa = res["P"][n_occ:] & (fr[:, 2] < zmax)
            a.scatter(fr[fa, 0], fr[fa, 1], s=1, c="#f2a6c8", zorder=0)
            if len(E):
                pe = res["PE"]
                a.scatter(E[pe, 0], E[pe, 1], s=1.5, c=col)
        a.scatter(cam[:, 0], cam[:, 1], marker="^", s=50, c="k", zorder=5, label="camera")
        for i, (o, b) in enumerate(zip(objs, boxes_for(objs, boxes))):
            cr = box_corners(b)[[0, 2, 6, 4, 0]]
            hid = o["vis"] < ALPHA
            ec = "#1a9e4b" if (hid and o["found"]) else ("#b30000" if hid else "#888888")
            a.plot(cr[:, 0], cr[:, 1], color=ec, lw=2.2 if hid else 1)
            if hid:
                a.text(b["centroid"][0], b["centroid"][1], o["label"], fontsize=8, color=ec, ha="center",
                       weight="bold", bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1))
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(titles[c], fontsize=10)
    # held-out views of the focus objects
    rot = ROT_K.get(room.meta.get("sky_direction", "Up"), 0)
    ptr, idx = room.occ_vis
    for j, oi in enumerate(focus):
        o = objs[oi]
        best = max(range(k, room.P), key=lambda f: np.isin(idx[ptr[f]:ptr[f + 1]], o["surf"]).sum())
        im = rgb(room, best)
        H, W = im.shape[:2]
        pts = np.r_[occ[o["surf"][P[o["surf"]]]], E[o["extra"][res["PE"][o["extra"]]]] if len(o["extra"]) else
                    np.zeros((0, 3))]
        uv, z = project(room, best, pts)
        ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv = rot_uv(uv[ok], W, H, rot)
        a = fig.add_subplot(gs[0, 3 + j])
        a.imshow(np.rot90(im, rot))
        a.scatter(uv[:, 0], uv[:, 1], s=14, c="#1aff6b", edgecolors="k", linewidths=0.3, alpha=0.9)
        buv, bz = project(room, best, box_corners(boxes_for(objs, boxes)[oi]))
        if (bz > 0.1).all():
            buv = rot_uv(buv, W, H, rot)
            for e0, e1 in [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7),
                           (6, 7)]:
                a.plot(buv[[e0, e1], 0], buv[[e0, e1], 1], color="#1aff6b", lw=1.2)
        h_, w_ = np.rot90(im, rot).shape[:2]
        a.set_xlim(0, w_ - 1); a.set_ylim(h_ - 1, 0)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{o['label']}: {o['vis']:.0%} seen, {o['cov']:.0%} predicted\n(frame the model never got)",
                    fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def boxes_for(objs, boxes):
    """Boxes aligned with room_objects order (it drops boxes with no voxels): greedy match by label + order."""
    out, used = [], set()
    for o in objs:
        for i, b in enumerate(boxes):
            if i not in used and b["label"] == o["label"]:
                out.append(b); used.add(i); break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--vid", default="47334240")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--frames", default=None, help="comma-separated pool frames for the depth figure")
    ap.add_argument("--focus", default=None, help="comma-separated object indices for the held-out panels")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, probe, teacher = load()
    import json
    if a.scan:
        test = json.loads((RUN / "split.json").read_text())["test"]
        for vid in test:
            room = Room(PACKS / vid, DEV, model.token_cache)
            res = run_room(room, model, probe, a.k)
            for i, o in enumerate(res["objs"]):
                if o["vis"] < ALPHA:
                    print(f"{vid} obj {i} {o['label']:<10} vis {o['vis']:.2f} cov {o['cov']:.2f} "
                          f"prec {o['prec']:.2f} found {o['found']}")
        return
    room = Room(PACKS / a.vid, DEV, model.token_cache)
    frames = [int(f) for f in a.frames.split(",")] if a.frames else [0, a.k // 2, a.k - 1]
    fig_depth(room, model, teacher, frames, OUT / f"depth_{a.vid}.png")
    res = run_room(room, model, probe, a.k)
    focus = [int(f) for f in a.focus.split(",")] if a.focus else None
    fig_hidden(room, res, a.k, OUT / f"hidden_{a.vid}_k{a.k}.png", focus)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
