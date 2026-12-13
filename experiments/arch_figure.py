"""Conference-style architecture figure built from REAL data of one test room:
  (a) the posed input frames, (b) frozen DINOv2 patch tokens, (c) the model's own geometry stream: every patch's
  predicted 3D point (top-down), cameras, and one zoomed 30 cm cell with the cross-view links the geometry prior
  allows (line opacity = prior weight softmax_j(beta log P_ij)), (d) geometry-prior attention + scene memory + query,
  (e) what the model captures as cameras are added: k = 1, 2, 3, 5, 10, 20 (seen / hidden-predicted / missed).

  python experiments/arch_figure.py          ->  experiments/plots/main/arch_figure.{png,pdf}
  (data cached in results/fair_eval/arch_fig_<room>.npz; --refresh recomputes)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ROOM = "48018381"
KS = (1, 2, 3, 5, 10, 20)
K_GEO = 3
CACHE = ROOT / "results" / "fair_eval" / f"arch_fig_{ROOM}.npz"
OUT = ROOT / "experiments" / "plots" / "main" / "arch_figure"
INK, SOFT, FAINT = "#14213d", "#5c677d", "#adb5bd"
RED, TEAL, BLUE, VIOLET = "#e63946", "#1f8a7e", "#3a6ff7", "#7048e8"
VCOL = ("#3a6ff7", "#f08c00", "#2a9d8f")
MAP = {"seen": "#1d6f6a", "comp": "#52d273", "miss": "#ffb347", "fa": "#ff4fb8", "empty": "#eeeeee"}


# ------------------------------------------------------------------ data
def compute():
    import torch
    from baseline_views import Plan
    from eval.probe import OccupancyProbe
    from models import get_model
    from models.depth_fuse import cell_neighbours
    from utils.features import load_pool_images
    from utils.gpu import limit_gpu
    from utils.room import Room
    from utils.scene_viz import predict

    dev = "cuda" if "--gpu" in sys.argv else "cpu"
    if dev == "cuda":
        limit_gpu(0.15)
    pack = ROOT / "data" / "processed" / "packs" / ROOM
    model = get_model("dinov2_depth_fuse").to(dev).eval()
    pr = OccupancyProbe(model.out_dim + model.query_dim, 128).to(dev)
    pr.load_state_dict(torch.load(ROOT / "results" / "performance" / "dinov2_depth_fuse" / "probe_R.pt",
                                  map_location=dev))
    pr.eval()
    rm = Room(pack, dev, model.token_cache)
    pl = Plan(rm)
    out = dict(occ2=pl.P2(rm.occ[pl.bo]), free2=pl.P2(rm.free[pl.bf]), lo=pl.lo, hi=pl.hi,
               vox=float(np.load(pack / "pack.npz")["voxel"]))
    Cw, Rw = rm.C.cpu().numpy(), rm.R.cpu().numpy()
    fwd = Rw[:, :, 2] - (Rw[:, :, 2] @ pl.up)[:, None] * pl.up
    out["cam2"], out["fwd2"] = pl.P2(Cw), pl.P2(fwd / np.linalg.norm(fwd, axis=1, keepdims=True))
    cap = {}
    orig = model.mix

    def hook(s, pts, sig, view, k):
        cap.update(pts=pts.float().cpu().numpy(), sig=sig.float().cpu().numpy(), view=view.cpu().numpy())
        return orig(s, pts, sig, view, k)
    model.mix = hook
    with torch.no_grad():
        for k in KS:
            S = np.arange(k)
            r = predict(rm, model, pr, S)
            out[f"seen_{k}"] = r["seen"][pl.bo]
            out[f"p_{k}_o"] = r["P"][:len(rm.occ)][pl.bo]
            out[f"p_{k}_f"] = r["P"][len(rm.occ):][pl.bf]
            if k == K_GEO:
                center = Cw[S].mean(0)                       # model.scene centres points on the mean camera
                pw = cap["pts"] + center
                out["geo_p2"], out["geo_view"], out["geo_sig"] = pl.P2(pw), cap["view"], cap["sig"]
                out["geo_h"] = pw @ pl.up - pl.floor
                nb = cell_neighbours(torch.from_numpy(cap["pts"]), torch.from_numpy(cap["view"]), model.cell,
                                     model.m).numpy()
                out["geo_nb"] = nb
                out["beta"] = float(model.cross[0].beta.mean())
                out["c"] = float(model.cross[0].c)
                out["geo_pts"] = cap["pts"]
    imgs, _ = load_pool_images(pack)
    from PIL import Image
    out["imgs"] = np.stack([np.asarray(Image.fromarray(imgs[i]).resize((imgs.shape[2] // 3, imgs.shape[1] // 3)))
                            for i in range(K_GEO)])
    np.savez_compressed(CACHE, **out)


# ------------------------------------------------------------------ drawing helpers
def rbox(fig, x, y, w, h, fc, ec, lw=1.2, ls="-", r=0.012, z=-2):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", transform=fig.transSubfigure,
                                  fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def farrow(fig, p, q, color="#6c757d", lw=1.6, rad=0.0, ls="-"):
    fig.add_artist(FancyArrowPatch(p, q, transform=fig.transSubfigure, arrowstyle="-|>", mutation_scale=13, color=color,
                                   lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=5))


def topdown(a, d, k, mode="pred", cams=True, ms=2.0):
    vox = float(d["vox"])
    xo, xf = d["occ2"], d["free2"]
    ij_o, ij_f = np.floor(xo / vox).astype(int), np.floor(xf / vox).astype(int)
    cells, inv = np.unique(np.r_[ij_o, ij_f], axis=0, return_inverse=True)
    inv = inv.ravel(); co, cf = inv[:len(ij_o)], inv[len(ij_o):]
    cen = (cells + 0.5) * vox
    n = len(cells)
    seen = d[f"seen_{k}"].astype(float)
    po = d[f"p_{k}_o"].astype(float) if mode == "pred" else seen
    pf = d[f"p_{k}_f"].astype(float) if mode == "pred" else np.zeros(len(xf))
    ns = np.bincount(co, minlength=n); nsp = np.bincount(co, weights=po, minlength=n)
    nss = np.bincount(co, weights=seen, minlength=n)
    nf = np.bincount(cf, minlength=n); nfp = np.bincount(cf, weights=pf, minlength=n)
    has = ns > 0; hit = has & (nsp >= 0.5 * ns)
    cat = {MAP["seen"]: hit & (nss >= 0.5 * ns), MAP["comp"]: hit & (nss < 0.5 * ns), MAP["miss"]: has & ~hit,
           MAP["fa"]: ~has & (nf > 0) & (nfp >= 0.5 * np.maximum(nf, 1)),
           MAP["empty"]: ~has & (nf > 0) & (nfp < 0.5 * nf)}
    for col, msk in cat.items():
        a.scatter(cen[msk, 0], cen[msk, 1], s=ms, c=col, marker="s", lw=0)
    if cams:
        draw_cams(a, d, range(k))
    a.set_aspect("equal"); a.set_xlim(d["lo"][0], d["hi"][0]); a.set_ylim(d["lo"][1], d["hi"][1])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color("#dfe3e8")
    hid = ~d[f"seen_{k}"]
    return d[f"seen_{k}"].mean(), (d[f"p_{k}_o"] & hid).sum() / max(hid.sum(), 1)


def draw_cams(a, d, idx, colors=None, L=0.55, alpha=0.30):
    for j, f in enumerate(idx):
        c, g = d["cam2"][f], d["fwd2"][f] * L
        side = np.array([-g[1], g[0]]) * 0.6
        col = colors[j] if colors else INK
        a.add_patch(Polygon([c, c + g + side, c + g - side], closed=True, fc=col, ec=col, alpha=alpha, lw=0.6,
                            zorder=6))
        a.plot(*c, "o", color=col, ms=3.2, zorder=7)


# ------------------------------------------------------------------ figure
def figure(d, size=(17.9, 5.0), parent=None, rect=None, fs=1.0):
    """Standalone (parent=None) or drawn as a vector subfigure of `parent` in rect (x, y, w, h) figure fractions;
    fs scales every font."""
    plt.rcParams.update({"font.family": "Segoe UI", "mathtext.fontset": "dejavusans"})
    if parent is None:
        fig = plt.figure(figsize=size)
    else:
        x, y, w, h = rect
        gs = parent.add_gridspec(3, 3, width_ratios=[x, w, 1 - x - w], height_ratios=[1 - y - h, h, y],
                                 left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
        fig = parent.add_subfigure(gs[1, 1])
        fig.set_facecolor("none")
        size = (parent.get_figwidth() * w, parent.get_figheight() * h)
    asp = size[0] / size[1]
    if parent is None:
        fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transSubfigure, fc="white", ec="none", zorder=-10))
    rbox(fig, 0.003, 0.03, 0.612, 0.94, "#f2faf8", "none", r=0.02, z=-5)
    rbox(fig, 0.622, 0.03, 0.375, 0.94, "#fafbfc", "none", r=0.02, z=-5)
    fig.text(0.012, 0.935, "OUR PIPELINE  ·  any cross-view mixer fits the red slot", fontsize=10.5 * fs, weight="bold",
             color=TEAL)
    fig.text(0.632, 0.935, "WHAT THE MODEL CAPTURES AS CAMERAS ARE ADDED  (first k frames)",
             fontsize=10.5 * fs, weight="bold", color=INK)
    im = d["imgs"]
    H, W = im.shape[1:3]

    # (a) input frames, stacked ------------------------------------------------------------
    fig.text(0.012, 0.865, "(a) k posed RGB frames", fontsize=10 * fs, weight="bold", color=INK)
    fig.text(0.012, 0.825, r"$I_i,\ (R_i, C_i)$", fontsize=10 * fs, color=SOFT)
    h_ = 0.27
    w_ = h_ / asp * W / H
    for j in range(K_GEO - 1, -1, -1):
        a = fig.add_axes([0.014 + j * 0.014, 0.45 - j * 0.11, w_, h_])
        a.imshow(im[j]); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(VCOL[j]); sp.set_linewidth(2.4)
    fig.text(0.014 + 0.5 * (w_ + 0.028), 0.14, "frames 1 · 2 · 3 (colour = view)", fontsize=8.3 * fs, color=SOFT,
             ha="center")
    xa_end = 0.014 + 2 * 0.014 + w_
    farrow(fig, (xa_end + 0.004, 0.58), (xa_end + 0.02, 0.58))

    # (b) encoder ---------------------------------------------------------------------------
    xb = xa_end + 0.026
    wb = 0.062
    fig.text(xb, 0.865, "(b) frozen DINOv2", fontsize=10 * fs, weight="bold", color=INK)
    fig.text(xb, 0.825, r"$s_i = W t_i + \phi(\mathrm{ray}_i)$", fontsize=10 * fs, color=SOFT)
    a = fig.add_axes([xb, 0.47, wb, wb * asp * H / W])
    a.imshow(im[0], alpha=0.85); a.set_xticks([]); a.set_yticks([])
    for t in np.linspace(0, W, (18 if W > H else 14) + 1):
        a.axvline(t, color="white", lw=0.6)
    for t in np.linspace(0, H, (14 if W > H else 18) + 1):
        a.axhline(t, color="white", lw=0.6)
    for sp in a.spines.values():
        sp.set_color(VCOL[0]); sp.set_linewidth(2.4)
    g = np.random.default_rng(1)
    for i in range(9):
        fig.add_artist(Rectangle((xb + 0.006 + (i % 3) * 0.018, 0.22 + (i // 3) * 0.055), 0.015, 0.045,
                                 transform=fig.transSubfigure, fc=matplotlib.cm.viridis(g.random()), ec="white",
                                 lw=0.8, alpha=0.9))
    fig.text(xb + wb / 2, 0.16, "14×18 tokens / frame", fontsize=8.3 * fs, color=SOFT, ha="center")
    farrow(fig, (xb + wb + 0.004, 0.58), (xb + wb + 0.02, 0.58))

    # (c) geometry stream -------------------------------------------------------------------
    xc = xb + wb + 0.034
    wc = 0.143
    fig.text(xc, 0.865, "(c) each patch → a 3D point", fontsize=10 * fs, weight="bold", color=BLUE)
    fig.text(xc, 0.825, r"$z_i = h_0(s_i)\ \to$ frozen depth decoder $\to\ \mathbf{p}_i,\ \sigma_i$",
             fontsize=10 * fs, color=SOFT)
    ac = fig.add_axes([xc, 0.12, wc, wc * asp * 0.88])
    ac.scatter(d["occ2"][:, 0], d["occ2"][:, 1], s=0.6, c="#d9dde2", lw=0)
    p2, view, hgt = d["geo_p2"], d["geo_view"], d["geo_h"]
    ok = (hgt > 0.1) & (hgt < 2.2)
    for v in range(K_GEO):
        m = ok & (view == v)
        ac.scatter(p2[m, 0], p2[m, 1], s=7, c=VCOL[v], lw=0, alpha=0.8)
    draw_cams(ac, d, range(K_GEO), colors=VCOL, L=0.6, alpha=0.35)
    pts, nb, sig, beta, c = d["geo_pts"], d["geo_nb"], d["geo_sig"], d["beta"], d["c"]
    RAD = 0.6
    L = (nb >= 0).sum(1) * ok
    D2 = ((p2[:, None] - p2[None]) ** 2).sum(-1)
    score = np.where(ok, (D2 < RAD ** 2).astype(float) @ L, -1)
    ctr = p2[int(np.argmax(score))]
    members = np.flatnonzero(ok & (((p2 - ctr) ** 2).sum(1) < RAD ** 2))
    ac.add_patch(Circle(ctr, RAD, fc="none", ec=INK, lw=1.2, ls="--", zorder=8))
    ac.set_aspect("equal"); ac.set_xlim(d["lo"][0], d["hi"][0]); ac.set_ylim(d["lo"][1], d["hi"][1])
    ac.set_xticks([]); ac.set_yticks([])
    for sp in ac.spines.values():
        sp.set_color("#dfe3e8")
    # zoom: every link the attention allows inside the window, weight = prior softmax over j
    wz = 0.075
    az = fig.add_axes([xc + wc + 0.01, 0.42, wz, wz * asp])
    inwin = np.zeros(len(pts), bool); inwin[members] = True
    nlink = 0
    for i in members:
        js = nb[i][nb[i] >= 0]
        if not len(js):
            continue
        var = sig[i] ** 2 + sig[js] ** 2 + c ** 2
        logp = -((pts[i] - pts[js]) ** 2).sum(1) / (2 * var) - 0.5 * np.log(var)
        w = np.exp(beta * logp - (beta * logp).max()); w /= w.sum()
        for j, wj in zip(js, w):
            if inwin[j]:
                nlink += 1
                az.plot(*np.c_[p2[i], p2[j]], color=INK, lw=0.3 + 2.0 * wj, alpha=0.12 + 0.55 * wj, zorder=1)
    for v in range(K_GEO):
        m = members[view[members] == v]
        az.scatter(p2[m, 0], p2[m, 1], s=16, c=VCOL[v], ec="white", lw=0.4, zorder=3)
    az.set_xlim(ctr[0] - RAD, ctr[0] + RAD); az.set_ylim(ctr[1] - RAD, ctr[1] + RAD); az.set_aspect("equal")
    az.set_xticks([]); az.set_yticks([])
    for sp in az.spines.values():
        sp.set_color(INK); sp.set_linestyle("--")
    fig.add_artist(ConnectionPatch((ctr[0] + RAD, ctr[1]), (0, 0.5), "data", "axes fraction", axesA=ac, axesB=az,
                                   color=INK, lw=0.9, ls="--"))
    xz = xc + wc + 0.01 + wz / 2
    fig.text(xz, 0.385, f"zoom (1.2 m): {nlink} allowed links.\nA patch attends only to\nother-view patches in\n"
             "its 30 cm 3D cell", fontsize=8.1 * fs, color=SOFT, ha="center", va="top", linespacing=1.3)
    fig.text(xz, 0.19, "line weight =\n" + r"softmax$_j(\beta\log P_{ij})$", fontsize=8.1 * fs, color=INK,
             ha="center", va="top", linespacing=1.3)
    fig.text(0.012, 0.075, "training only (our pipeline): depth target $z^*$ from sensor depth  ·  occupancy labels on "
             "seen + NEAR-hidden voxels", fontsize=8.2 * fs, color=TEAL, style="italic")
    fig.text(0.012, 0.045, "· EMA teacher on frames that see the hidden part  (paper recipes supervise only what the "
             "given frames see)", fontsize=8.2 * fs, color=TEAL, style="italic")

    # (d) architecture slot + memory + query --------------------------------------------------
    xd = xc + wc + 0.01 + wz + 0.016
    wd = 0.092
    cx = xd + wd / 2
    farrow(fig, (xd - 0.014, 0.63), (xd - 0.001, 0.63))
    rbox(fig, xd, 0.48, wd, 0.32, "#fdecee", RED, lw=2.2, z=1)
    fig.text(cx, 0.765, "OUR ARCHITECTURE", fontsize=9 * fs, weight="bold", color=RED, ha="center", zorder=3)
    fig.text(cx, 0.735, "geometry-prior\ncross-view\nattention ×2", fontsize=8.6 * fs, weight="bold", color=RED,
             ha="center", va="top", linespacing=1.2, zorder=3)
    fig.text(cx, 0.555, r"$\ell_{ij}=\frac{q_i^\top k_j}{\sqrt{d}}+\beta\log P_{ij}$", fontsize=10.5 * fs, color=INK,
             ha="center", zorder=3)
    fig.text(cx, 0.502, r"$O(kGm)$, not $O((kG)^2)$", fontsize=8.6 * fs, color=SOFT, ha="center", zorder=3)
    farrow(fig, (cx, 0.48), (cx, 0.43))
    rbox(fig, xd, 0.25, wd, 0.175, "white", VIOLET, lw=1.4, z=1)
    for i in range(16):
        fig.add_artist(Ellipse((xd + 0.012 + (i % 8) * 0.0098, 0.39 - (i // 8) * 0.04), 0.0075, 0.0075 * asp,
                               transform=fig.transSubfigure, fc=VIOLET, alpha=0.35 + 0.05 * (i % 8), ec="none",
                              zorder=3))
    fig.text(cx, 0.27, "scene memory\n128 latents\nread · think ×3 · write", fontsize=8.0 * fs, color=VIOLET,
             ha="center", linespacing=1.2, zorder=3)
    farrow(fig, (cx, 0.25), (cx, 0.205))
    fig.text(cx, 0.19, "query any 3D point $x$:", fontsize=8.3 * fs, color=INK, ha="center", va="top")
    fig.text(cx, 0.145, "$p(x)$ = probe[ seen-view feats\n+ gate$\\cdot$memory$(x)$ ]", fontsize=8.0 * fs, color=INK,
             ha="center", va="top", linespacing=1.3)
    farrow(fig, (xd + wd + 0.002, 0.63), (0.632, 0.63), color=RED, lw=2.0)

    # (e) progression ------------------------------------------------------------------------
    x0, cw, ch = 0.638, 0.116, 0.40
    for i, k in enumerate(KS):
        r_, c_ = divmod(i, 3)
        a = fig.add_axes([x0 + c_ * (cw + 0.006), 0.47 - r_ * (ch + 0.03), cw, ch])
        seen, fill = topdown(a, d, k)
        a.text(0.03, 0.97, f"k = {k}", transform=a.transAxes, fontsize=10.5 * fs, weight="bold", color=INK, va="top")
        a.text(0.97, 0.03, f"seen {seen:.0%}\nhidden filled {fill:.0%}", transform=a.transAxes, fontsize=7.8 * fs,
               color=TEAL, ha="right", va="bottom", weight="bold", linespacing=1.25)
    sq = dict(marker="s", ls="", ms=7)
    fig.legend(handles=[Line2D([], [], color=MAP["seen"], label="seen surface", **sq),
                        Line2D([], [], color=MAP["comp"], label="hidden surface, predicted", **sq),
                        Line2D([], [], color=MAP["miss"], label="surface missed", **sq),
                        Line2D([], [], color=MAP["fa"], label="empty predicted as surface", **sq),
                        Line2D([], [], marker="^", ls="", color=INK, ms=6, label="camera")],
               loc="lower center", bbox_to_anchor=(0.805, -0.005), ncol=5, fontsize=7.6 * fs, frameon=False,
               handletextpad=0.15, columnspacing=0.6)
    return fig


def main():
    warnings.filterwarnings("ignore")
    if "--refresh" in sys.argv or not CACHE.exists():
        compute()
    d = dict(np.load(CACHE, allow_pickle=True))
    fig = figure(d)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{OUT}.png", dpi=220); fig.savefig(f"{OUT}.pdf")
    print(f"saved {OUT}.png/.pdf")


if __name__ == "__main__":
    main()
