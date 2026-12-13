"""Figure layout (conference style) and drawing helpers: frustums, 3D boxes on photos, overhead maps."""
from __future__ import annotations

import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.arkit import rot_uv

SEEN, HIDDEN = "#1a9e3a", "#e03030"
STATUS_COL = {"visible": "#1a9e3a", "not visible": "#e03030"}
CREDIT = "#8fdc9c"                     # light green: hidden voxels credited because their object is visible
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
TITLE = dict(fontsize=20, weight="bold", pad=12)


def new_figure():
    """2x2 panels with room for a caption underneath."""
    fig = plt.figure(figsize=(18, 17))
    gs = fig.add_gridspec(2, 2, left=0.04, right=0.96, top=0.96, bottom=0.17, hspace=0.16, wspace=0.10)
    return fig, gs


def finish(fig, caption, path, width=150):
    """Caption under the panels: bold 'Figure N.' then the wrapped text."""
    label, rest = caption.split(".", 1)
    text = textwrap.fill(label + "." + rest, width=width)
    text = text.replace(label + ".", r"$\bf{" + label.replace(" ", r"\ ") + ".}$", 1)
    fig.text(0.04, 0.135, text, fontsize=15, va="top", linespacing=1.5)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def smooth(y, window: int = 7) -> np.ndarray:
    """Centred moving average; the window shrinks at the ends so the first and last points stay put."""
    y = np.asarray(y, float)
    h = window // 2
    out = np.empty_like(y)
    for i in range(len(y)):
        r = min(h, i, len(y) - 1 - i)
        out[i] = np.nanmean(y[i - r:i + r + 1])
    return out


def draw_frustum(ax, R, c, intr, W, H, depth, color, lw=1.5, top_down=False):
    fx, fy, cx, cy = intr
    px = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    pts = np.stack([(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy, np.ones(4)], 1) * depth @ R.T + c
    dims = slice(0, 2) if top_down else slice(0, 3)
    for p in pts:
        ax.plot(*np.stack([c, p])[:, dims].T, color=color, lw=lw)
    ax.plot(*np.vstack([pts, pts[:1]])[:, dims].T, color=color, lw=lw)


def draw_box_on_image(ax, b, R, c, intr, W, H, k, color, near=0.1, lw=2.5):
    """Project a 3D box onto the (upright) photo, clipping edges at the near plane."""
    q = (b["corners"] - c) @ R
    for i, j in EDGES:
        a, e = q[i].copy(), q[j].copy()
        if a[2] < near and e[2] < near:
            continue
        if a[2] < near:
            a = a + (e - a) * (near - a[2]) / (e[2] - a[2])
        if e[2] < near:
            e = e + (a - e) * (near - e[2]) / (a[2] - e[2])
        fx, fy, cx, cy = intr
        uu = np.array([a[0] / a[2] * fx + cx, e[0] / e[2] * fx + cx])
        vv = np.array([a[1] / a[2] * fy + cy, e[1] / e[2] * fy + cy])
        uu, vv = rot_uv(uu, vv, W, H, k)
        ax.plot(uu, vv, color=color, lw=lw)


def overhead_base(ax, centres, s, R, c, K, W, H, D, zoom=True):
    """Top view: all voxels (grey), where the depth rays stopped (black), the camera (red triangle)."""
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:H:2, 0:W:2]
    d = D[vv, uu]; m = d > 0
    surf = np.stack([(uu - cx) / fx * d, (vv - cy) / fy * d, d], -1)[m] @ R.T + c
    ax.scatter(centres[:, 0], centres[:, 1], s=3, c="#dddddd")
    ax.scatter(surf[:, 0], surf[:, 1], s=1, c="k", alpha=0.25)
    ax.plot(*c[:2], "r^", ms=12)
    if zoom:
        pts = np.vstack([centres[s["inside"]][:, :2], c[None, :2]])
        ax.set_xlim(pts[:, 0].min() - 0.4, pts[:, 0].max() + 0.4)
        ax.set_ylim(pts[:, 1].min() - 0.4, pts[:, 1].max() + 0.4)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
