"""Two-figure walkthrough of the voxel / visibility pipeline on one ARKitScenes frame.

  results/analysis/01_image_depth_mesh_voxels.png   photo -> depth -> mesh -> voxels
  results/analysis/02_space_pose_occlusion.png      voxel space -> camera pose -> seen / hidden (occlusion)

Same loaders and visibility rule as coverage_analysis.py. Read-only: changes no data.
    python analysis/visualize_pipeline.py [--vid 42446535] [--frame_idx 269]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work
from utils.arkit import ROT_K, load_boxes, load_video, read_ply_mesh, rot_uv, sky_direction  # noqa: E402
from utils.geometry import project, visibility, voxel_centres  # noqa: E402
from utils.objects import OBJ_THR, coverage_over_views, object_stats  # noqa: E402
from utils.paths import RAW_3DOD as ROOT, RESULTS  # noqa: E402
from utils.plotting import (CREDIT, EDGES, HIDDEN, SEEN, STATUS_COL, TITLE, draw_box_on_image,  # noqa: E402
                            draw_frustum, finish, new_figure, overhead_base)
from utils.selection import greedy_dense  # noqa: E402

OUT = RESULTS / "analysis"


# --------------------------------------------------------------------------- figure 1
def figure1(rgb, D, verts, cols, tris, voxel, crop_c, view_az, t, path, crop=1.0, k=0, vid="", n_frames=0):
    half = crop / 2
    lo, hi = crop_c - half, crop_c + half
    in_box = np.all(np.abs(verts - crop_c) < half, axis=1)
    T = tris[in_box[tris].all(1)]

    fig, gs = new_figure()

    ax = fig.add_subplot(gs[0, 0]); ax.imshow(np.rot90(rgb, k)); ax.axis("off")
    ax.set_title("(a) Image", **TITLE)

    ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(np.rot90(D, k), cmap="turbo"); ax.axis("off")
    cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("metres", fontsize=12)
    ax.set_title("(b) Depth", **TITLE)

    def box3d(ax):
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m, up)")
        ax.view_init(elev=8, azim=view_az + 35); ax.set_box_aspect(None, zoom=1.3)

    ax = fig.add_subplot(gs[1, 0], projection="3d")
    ax.add_collection3d(Poly3DCollection(verts[T], facecolors=cols[T].mean(1) / 255.0,
                                         edgecolors=(0, 0, 0, 0.35), linewidths=0.12))
    box3d(ax)
    ax.set_title("(c) Mesh", **TITLE)

    ax = fig.add_subplot(gs[1, 1], projection="3d")
    P, Pc = verts[in_box], cols[in_box] / 255.0
    g0 = np.floor(lo / voxel).astype(int)
    idx = np.floor(P / voxel).astype(int) - g0
    n = int(np.ceil(2 * half / voxel)) + 1
    ok = np.all((idx >= 0) & (idx < n), 1)
    idx, Pc = idx[ok], Pc[ok]
    occ = np.zeros((n, n, n), bool); occ[tuple(idx.T)] = True
    csum = np.zeros((n, n, n, 3)); cnt = np.zeros((n, n, n, 1))
    np.add.at(csum, tuple(idx.T), Pc); np.add.at(cnt, tuple(idx.T), 1)
    fc = np.concatenate([csum / np.maximum(cnt, 1), np.ones((n, n, n, 1))], -1)
    X, Y, Z = np.meshgrid(*[(np.arange(n + 1) + g0[i]) * voxel for i in range(3)], indexing="ij")
    ax.voxels(X, Y, Z, occ, facecolors=fc, edgecolors=(0, 0, 0, 0.5), linewidth=0.3)
    box3d(ax)
    ax.set_title("(d) Voxels", **TITLE)

    finish(fig, f"Figure 1. From a photo to voxels (ARKitScenes room {vid}, frame {t}). "
                f"(a) Image: the RGB frame, {rgb.shape[1]}x{rgb.shape[0]} pixels. "
                f"(b) Depth: distance from the camera to the first surface at each pixel, in metres (LiDAR). "
                f"(c) Mesh: the room surface as small triangles, provided with the dataset (fused from the depth of "
                f"all {n_frames} frames); shown is a {crop:g} m cube around what the photo sees ({len(T):,} "
                f"triangles, each coloured by the colour stored at its corners). "
                f"(d) Voxels: the same cube cut into {voxel*100:.0f} cm cells; a cell is occupied if the mesh "
                f"passes through it ({occ.sum():,} cells, each coloured by the mean colour of its mesh points).",
           path)


# --------------------------------------------------------------------------- figure 2
def figure2(rgb, D, centres, s, R_c2w, C, intr, voxel, t, path, k=0, vid=""):
    R, c, K = R_c2w[t], C[t], intr[t]
    H, W = D.shape
    fig, gs = new_figure()

    # (a) voxel space: the whole room
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.scatter(centres[:, 0], centres[:, 1], centres[:, 2], s=1.5, c=centres[:, 2], cmap="viridis",
               depthshade=False)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m, up)")
    ext = np.ptp(centres, axis=0)
    ax.set_box_aspect(ext.copy(), zoom=1.15); ax.view_init(elev=30, azim=-60)
    ax.set_title("(a) Space", **TITLE)

    # 2. camera pose in that space (top-down)
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(centres[:, 0], centres[:, 1], s=2, c="#c8c8c8")
    ax.plot(C[:, 0], C[:, 1], color="orange", lw=1, label="camera path")
    draw_frustum(ax, R, c, K, W, H, depth=2.0, color="red", lw=2, top_down=True)
    ax.plot(*c[:2], "r^", ms=12, label="camera position")
    ax.annotate("", xy=c[:2] + R[:2, 2] * 0.8, xytext=c[:2], arrowprops=dict(color="red", width=2))
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=10)
    ins = ax.inset_axes([0.0, 0.0, 0.3, 0.3]); ins.imshow(np.rot90(rgb, k)); ins.set_xticks([]); ins.set_yticks([])
    ax.set_title("(b) Pose", **TITLE)

    # 3. occlusion on the photo: every voxel that projects into the image
    ax = fig.add_subplot(gs[1, 0]); img = np.rot90(rgb, k); ax.imshow(img)
    for key, col in [("hidden", HIDDEN), ("seen", SEEN)]:
        m = s[key]
        uu, vv = rot_uv(s["u"][m], s["v"][m], W, H, k)
        ax.scatter(uu, vv, s=float(np.clip(25000 / max(s["inside"].sum(), 1), 5, 28)), c=col, marker="s", edgecolors="none",
                   label=key)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off"); ax.legend(loc="lower left", fontsize=11)
    ax.set_title("(c) Occlusion", **TITLE)

    # 4. occlusion from above: measured surface (obstacles) vs voxels behind it
    ax = fig.add_subplot(gs[1, 1])
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:H:2, 0:W:2]
    d = D[vv, uu]; m = d > 0
    q = np.stack([(uu - cx) / fx * d, (vv - cy) / fy * d, d], -1)[m]
    surf = q @ R.T + c
    ax.scatter(centres[:, 0], centres[:, 1], s=3, c="#dddddd")
    ax.scatter(surf[:, 0], surf[:, 1], s=1, c="k", alpha=0.25, label="depth surface (obstacles)")
    for key, col in [("hidden", HIDDEN), ("seen", SEEN)]:
        mm = s[key]
        ax.scatter(centres[mm, 0], centres[mm, 1], s=18, c=col, marker="s", label=key)
    draw_frustum(ax, R, c, K, W, H, depth=3.3, color="red", lw=1, top_down=True)
    ax.plot(*c[:2], "r^", ms=12)
    sel = s["inside"]
    pts = np.vstack([centres[sel][:, :2], c[None, :2]])
    pad = 0.4
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad); ax.set_ylim(pts[:, 1].min() - pad,
                                                                         pts[:, 1].max() + pad)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right",
                                                                                     fontsize=10)
    ax.set_title("(d) Overhead", **TITLE)

    finish(fig, f"Figure 2. Visibility judged per voxel (room {vid}, frame {t}). "
                f"(a) Space: all {len(centres):,} occupied {voxel*100:.0f} cm voxels of the room "
                f"({ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} m), coloured by height. "
                f"(b) Pose: top view of the camera position (triangle), viewing direction (arrow) and field of "
                f"view (red) for this frame; orange is the path of all {len(C)} frames; inset is the photo. "
                f"(c) Occlusion: every voxel inside the field of view, drawn at its pixel; green = seen (its "
                f"distance matches the depth at that pixel), red = hidden (something nearer blocks it). "
                f"(d) Overhead: the same test from above, zoomed in; black points are where the depth rays stopped "
                f"(obstacles), green voxels lie on them and red voxels lie behind them. "
                f"In view {s['inside'].sum():,}, seen {s['seen'].sum():,}, hidden {s['hidden'].sum():,}.", path)


# --------------------------------------------------------------------------- object figures
def figure_o_wrt_o(rgb, D, centres, s, objs, R_c2w, C, intr, voxel, t, path, thr, k=0, vid="", curves=None):
    R, c, K = R_c2w[t], C[t], intr[t]
    H, W = D.shape
    fig, gs = new_figure()
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=v, lw=4, label=f"{n}") for n, v in STATUS_COL.items()]

    # (a) boxes on the photo
    ax = fig.add_subplot(gs[0, 0]); img = np.rot90(rgb, k); ax.imshow(img)
    labels = []
    for o in sorted(objs, key=lambda o: o["frac"]):            # draw weak boxes first, visible ones on top
        if not o["in_view"]:
            continue
        lw = 2.8 if o["status"] == "visible" else (1.8 if o["frac"] >= 0.25 else 1.0)
        draw_box_on_image(ax, o, R, c, K, W, H, k, STATUS_COL[o["status"]], lw=lw)
        u, v, z = project(o["m"][None], R, c, K)
        if z[0] > 0.1 and o["frac"] >= 0.10:                  # label only objects with a real share seen
            u, v = rot_uv(u, v, W, H, k)
            labels.append([float(np.clip(u[0], 3, img.shape[1] - 45)), float(np.clip(v[0], 6, img.shape[0] - 6)),
                           f"{o['name']} {100*o['frac']:.0f}%", STATUS_COL[o["status"]]])
    labels.sort(key=lambda L: L[1])
    for i in range(1, len(labels)):                           # push overlapping labels down
        for j in range(i):
            if abs(labels[i][0] - labels[j][0]) < 45 and abs(labels[i][1] - labels[j][1]) < 8:
                labels[i][1] = labels[j][1] + 8
    for u, v, txt, col in labels:
        ax.text(u, v, txt, fontsize=12, weight="bold", color="white",
                bbox=dict(facecolor=col, alpha=0.9, pad=2, edgecolor="none"))
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off")
    ax.set_title("(a) Objects", **TITLE)

    # (b) overhead: every box footprint in the room, coloured by status
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(centres[:, 0], centres[:, 1], s=2, c="#dddddd")
    for o in objs:
        foot = o["corners"][[0, 1, 2, 3, 0], :2]
        col = STATUS_COL[o["status"]]
        ax.fill(foot[:, 0], foot[:, 1], color=col, alpha=0.35)
        ax.plot(foot[:, 0], foot[:, 1], color=col, lw=2)
        ax.text(*o["m"][:2], o["name"], fontsize=9, ha="center", va="center")
    draw_frustum(ax, R, c, K, W, H, depth=3.0, color="red", lw=1.5, top_down=True)
    ax.plot(*c[:2], "r^", ms=12)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(handles=handles, loc="upper right", fontsize=12)
    ax.set_title("(b) Overhead", **TITLE)

    # (c) objects vs voxels as greedy views are added
    ax = fig.add_subplot(gs[1, 0])
    kk = np.arange(1, len(curves["voxels"]) + 1)
    def smooth(y):
        """Monotone curve through the points where the object count changes (still passes through the data)."""
        from scipy.interpolate import PchipInterpolator
        ch = np.r_[0, np.nonzero(np.diff(y))[0] + 1, len(y) - 1]
        ch = np.unique(ch)
        xs = np.linspace(1, kk[-1], 400)
        return xs, PchipInterpolator(kk[ch], y[ch])(xs)
    ax.plot(*smooth(100 * curves["objects"]), color=SEEN, lw=3, label=f"objects visible (>= {100*thr:.0f}% of voxels)")
    ax.plot(*smooth(100 * curves["any"]), color=SEEN, lw=2, ls="--", label="objects seen at all")
    ax.plot(kk, 100 * curves["voxels"], color="#3b6fd8", lw=3, label="voxels seen")
    for key, col in [("objects", SEEN), ("voxels", "#3b6fd8")]:
        hit = np.nonzero(curves[key] >= 0.9)[0]
        if len(hit):
            ax.axvline(hit[0] + 1, color=col, ls=":", lw=1.5)
            right = hit[0] + 1 > 0.75 * kk[-1]
            ax.text(hit[0] + (-0.5 if right else 1.5), 30 if key == "objects" else 40, f"90% at k={hit[0]+1}",
                    color=col, fontsize=13, weight="bold", ha="right" if right else "left")
    ax.set_xlim(1, kk[-1]); ax.set_ylim(0, 102); ax.grid(alpha=0.3)
    ax.set_xlabel("number of views k (greedy order)", fontsize=13); ax.set_ylabel("% of room", fontsize=13)
    ax.legend(loc="center right", fontsize=12)
    ax.set_title("(c) Views", **TITLE)

    # (d) 3D: room + boxes
    ax = fig.add_subplot(gs[1, 1], projection="3d")
    sub = centres[::3]
    ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=0.6, c="#c8c8c8", depthshade=False)
    for o in objs:
        for i, j in EDGES:
            seg = o["corners"][[i, j]]
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=STATUS_COL[o["status"]], lw=2)
    draw_frustum(ax, R, c, K, W, H, depth=1.2, color="red", lw=1.5)
    ax.set_box_aspect(np.ptp(centres, axis=0).copy(), zoom=1.15); ax.view_init(elev=35, azim=-60)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("(d) Boxes", **TITLE)

    n_vis = sum(o["status"] == "visible" for o in objs)
    finish(fig, f"Figure 3. Visibility judged per object (room {vid}, frame {t}). Each annotated 3D box owns the "
                f"occupied {voxel*100:.0f} cm voxels whose centres lie inside it; an object is visible (green) if "
                f"at least {100*thr:.0f}% of its voxels are seen, otherwise not visible (red). "
                f"(a) Objects: boxes in the camera's view drawn on the photo; objects with at least 10% of voxels seen are labelled with that %. "
                f"(b) Overhead: all box footprints in the room and the camera's field of view. "
                f"(c) Views: as greedy views are added, the share of objects that are visible (solid green), seen "
                f"at all (dashed) and the share of voxels seen (blue); dotted lines mark 90%. "
                f"(d) Boxes: the same boxes in 3D. This frame: {n_vis} of {len(objs)} objects visible.", path)


def figure_o_wrt_v(rgb, D, centres, s, objs, R_c2w, C, intr, voxel, t, path, thr, k=0, vid=""):
    R, c, K = R_c2w[t], C[t], intr[t]
    H, W = D.shape
    credit = np.zeros(len(centres), bool)
    for o in objs:
        if o["status"] == "visible":
            credit[o["idx"]] = True
    credit &= ~s["seen"]                                  # extra voxels the object rule counts as captured
    hidden_obj = s["hidden"] & ~credit
    size = float(np.clip(25000 / max(s["inside"].sum(), 1), 5, 28))
    fig, gs = new_figure()

    def photo(ax, use_credit, title):
        img = np.rot90(rgb, k); ax.imshow(img)
        layers = ([("hidden", s["hidden"], HIDDEN), ("seen", s["seen"], SEEN)] if not use_credit else
                  [("hidden", hidden_obj, HIDDEN), ("seen", s["seen"], SEEN),
                   ("credited (object visible)", credit & s["inside"], CREDIT)])
        for lab, m, col in layers:
            uu, vv = rot_uv(s["u"][m], s["v"][m], W, H, k)
            big = 3 if col == CREDIT else 1
            ax.scatter(uu, vv, s=size * big, c=col, marker="s", edgecolors="none", label=lab)
        ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off")
        ax.legend(loc="lower left", fontsize=11, markerscale=2)
        ax.set_title(title, **TITLE)

    def top(ax, use_credit, title):
        overhead_base(ax, centres, s, R, c, K, W, H, D)
        hid = hidden_obj if use_credit else s["hidden"]
        ax.scatter(centres[hid, 0], centres[hid, 1], s=18, c=HIDDEN, marker="s", label="hidden")
        ax.scatter(centres[s["seen"], 0], centres[s["seen"], 1], s=18, c=SEEN, marker="s", label="seen")
        if use_credit:
            ax.scatter(centres[credit, 0], centres[credit, 1], s=18, c=CREDIT, marker="s", label="credited")
            for o in objs:
                if o["status"] == "visible":
                    foot = o["corners"][[0, 1, 2, 3, 0], :2]
                    ax.plot(foot[:, 0], foot[:, 1], color=SEEN, lw=2)
        ax.legend(loc="upper right", fontsize=10)
        ax.set_title(title, **TITLE)

    photo(fig.add_subplot(gs[0, 0]), False, "(a) Voxel rule")
    photo(fig.add_subplot(gs[0, 1]), True, "(b) Object rule")
    top(fig.add_subplot(gs[1, 0]), False, "(c) Voxel rule")
    top(fig.add_subplot(gs[1, 1]), True, "(d) Object rule")

    n_vis = sum(o["status"] == "visible" for o in objs)
    finish(fig, f"Figure 4. Voxel visibility with and without the object rule (room {vid}, frame {t}). "
                f"Voxel rule: a voxel counts as captured only if this frame sees it (green); hidden voxels are red. "
                f"Object rule: if an object has at least {100*thr:.0f}% of its voxels seen, all of its voxels count "
                f"as captured, including the hidden ones (light green). "
                f"(a, b) On the photo: every voxel in the field of view, drawn at its pixel. "
                f"(c, d) Overhead, zoomed in; black points are where the depth rays stopped, green outlines in (d) "
                f"are the visible objects. {n_vis} objects pass the threshold and add {credit.sum():,} credited "
                f"voxels to the {s['seen'].sum():,} seen ones ({credit.sum() / max(s['seen'].sum(), 1):.0%} more).",
           path)


# --------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="Validation")
    p.add_argument("--vid", default="42446535")
    p.add_argument("--frame_idx", type=int, default=None, help="default: middle frame")
    p.add_argument("--voxel", type=float, default=0.10)
    p.add_argument("--crop", type=float, default=1.0, help="side of the 3D crop cube in figure 1 (m)")
    p.add_argument("--crop_on", choices=["near", "seen"], default="near",
                   help="crop centre: nearest half of the photo (close-ups) or median seen voxel (wide views)")
    p.add_argument("--obj_thr", type=float, default=OBJ_THR, help="object counts as visible if >= this fraction of its voxels is seen")
    p.add_argument("--out_dir", type=Path, default=None, help="default: results/analysis/<voxel cm>_octree")
    a = p.parse_args()

    vdir = ROOT / a.split / a.vid
    fdir = vdir / f"{a.vid}_frames"
    names, R_c2w, C, intr = load_video(fdir, a.vid)
    verts, cols, tris = read_ply_mesh(vdir / f"{a.vid}_3dod_mesh.ply")
    centres = voxel_centres(verts, a.voxel)
    t = a.frame_idx if a.frame_idx is not None else len(names) // 2
    D = np.asarray(Image.open(fdir / "lowres_depth" / names[t])).astype(np.float32) / 1000.0
    rgb = np.asarray(Image.open(fdir / "lowres_wide" / names[t]))
    R, c, K = R_c2w[t], C[t], intr[t]
    k = ROT_K[sky_direction(a.vid)]               # display only: turn images upright

    # crop centre for figure 1 = middle of the nearest half of what the photo sees
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:D.shape[0]:2, 0:D.shape[1]:2]
    d = D[vv, uu]
    keep = (d > 0) & (d <= np.median(d[d > 0]))
    q = np.stack([(uu - cx) / fx * d, (vv - cy) / fy * d, d], -1)[keep]
    crop_c = np.median(q @ R.T + c, axis=0)
    view_az = np.degrees(np.arctan2(R[1, 2], R[0, 2])) + 180

    if a.out_dir is None:
        a.out_dir = OUT / f"{round(a.voxel * 100)}_octree"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for old in ["00_image_to_voxels.png", "01_mesh_to_voxels.png", "02_visibility_test.png",
                "03_views_combine.png", "02_space_pose_occlusion.png"]:
        (a.out_dir / old).unlink(missing_ok=True)
    s = visibility(centres, D, R, c, K, a.voxel)
    if a.crop_on == "seen" and s["seen"].any():     # wide views: centre on the voxels the photo actually sees
        crop_c = np.median(centres[s["seen"]], axis=0)
    figure1(rgb, D, verts, cols, tris, a.voxel, crop_c, view_az, t, a.out_dir / "01_image_depth_mesh_voxels.png", crop=a.crop, k=k, vid=a.vid, n_frames=len(names))
    figure2(rgb, D, centres, s, R_c2w, C, intr, a.voxel, t, a.out_dir / "v_wrt_v.png", k=k, vid=a.vid)
    objs = object_stats(centres, s, load_boxes(vdir, a.vid), a.obj_thr)
    # coverage over views: seen set of every frame, greedy order, objects vs voxels
    M = np.stack([visibility(centres, np.asarray(Image.open(fdir / "lowres_depth" / n)).astype(np.float32) / 1000.0,
                             R_c2w[i], C[i], intr[i], a.voxel)["seen"] for i, n in enumerate(names)])
    cur = coverage_over_views(M, greedy_dense(M, 100), objs, a.obj_thr)
    figure_o_wrt_o(rgb, D, centres, s, objs, R_c2w, C, intr, a.voxel, t, a.out_dir / "o_wrt_o.png", a.obj_thr, k=k,
                   vid=a.vid, curves=cur)
    figure_o_wrt_v(rgb, D, centres, s, objs, R_c2w, C, intr, a.voxel, t, a.out_dir / "o_wrt_v.png", a.obj_thr, k=k, vid=a.vid)
    for o in sorted(objs, key=lambda o: -o["frac"]):
        print(f"  {o['name']:<14} {o['n']:5d} voxels  seen {100*o['frac']:5.1f}%  {o['status']}")
    print(f"room {a.vid} frame {t}: {len(verts):,} mesh vertices, {len(tris):,} triangles, {len(centres):,} voxels; "
          f"in view {s['inside'].sum()}, seen {s['seen'].sum()}, hidden {s['hidden'].sum()}")
    print(f"wrote 4 figures to {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
