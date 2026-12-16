"""Conference-style figure of WHERE DEPTH ENTERS our model (dinov2_depth_fuse), drawn around real data of one test
room (first 3 pool frames):
  top     training only: sensor depth -> frozen depth autoencoder E* -> z* (64-d per patch); D* decodes z* to a
          32-bin depth histogram (shown: the AE's reconstruction)
  middle  test time (RGB + poses only): DINOv2 -> s_i -> h0 -> z_hat -> frozen D* -> depth distribution -> 3D point
          p_i, sigma_i -> geometry-prior attention -> [s ; g] -> scene memory -> refined z_hat -> D* -> reading
          weights + free-space carving -> occupancy / probe
  dashed  the losses: L_depth = 1/2 sum (1 - cos(z_hat, z*)) on both student embeddings, L_occ, L_BYOL, L_keep
          (BYOL teacher views = student views + greedy views covering the asked near-hidden voxels,
          utils/hidden_targets.teacher_views; NOT all 100 views)
Sensor depth of the test room is drawn as a reference only (the model never gets depth; the teacher was trained on
training rooms).

  python experiments/depth_arch_figure.py      ->  experiments/plots/main/depth_architecture.{png,pdf}
  (an auto-drawn draft; the paper uses the redrawn report/figures/architecture.png. The data cache it writes,
   results/fair_eval/depth_arch_<room>.npz, feeds experiments/paper_figures.py.)
  (data cached in results/fair_eval/depth_arch_<room>.npz; --refresh recomputes, CPU)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ROOM = "48018381"
FR = (0, 1, 2)
CACHE = ROOT / "results" / "fair_eval" / f"depth_arch_{ROOM}.npz"
OUT = ROOT / "experiments" / "plots" / "main" / "depth_architecture"
INK, SOFT, FAINT = "#14213d", "#5c677d", "#adb5bd"
RED, TEAL, BLUE, VIOLET, ORANGE, GREY = "#e63946", "#1f8a7e", "#3a6ff7", "#7048e8", "#f08c00", "#868e96"
DCMAP = "turbo"


# ------------------------------------------------------------------ data
def compute():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from models import get_model
    from utils.depth import BINS, sensor_depth
    from utils.features import load_pool_images
    from utils.room import Room

    warnings.filterwarnings("ignore")
    pack = ROOT / "data" / "processed" / "packs" / ROOM
    model = get_model("dinov2_depth_fuse").eval()
    from models.depth_teacher import DepthTeacher
    teacher = DepthTeacher()
    teacher.load_state_dict(torch.load(ROOT / "checkpoints" / "depth_teacher" / "model.pt", map_location="cpu")["model"])
    teacher.eval()
    imgs, rk = load_pool_images(pack)
    dep = sensor_depth(pack)[list(FR)]
    lb = torch.log(torch.tensor(BINS))
    with torch.no_grad():
        zs = teacher.encode(torch.from_numpy(dep))                                    # (3, 64, 14, 18)
        rec = (F.softmax(teacher.decode(zs.permute(0, 2, 3, 1)), -1) * lb).sum(-1).exp()   # AE recon (m)
        rm = Room(pack, "cpu", model.token_cache)
        v = rm.views(np.array(FR))
        mask = torch.ones(1, len(FR), dtype=torch.bool)
        _, _, _, dl = model.scene(v.tokens[None].float(), v.R[None], v.C[None], v.intr[None], mask)
        z0, z = (e[0] for e in model._z)                                               # (3, 64, 14, 18)
        p0 = F.softmax(model.decode(z0.permute(0, 2, 3, 1)), -1)                       # (3, 14, 18, 32)
        d0 = (p0 * lb).sum(-1).exp()
        d1 = (F.softmax(dl[0].float(), 1).permute(0, 2, 3, 1) * lb).sum(-1).exp()
        cos0 = F.cosine_similarity(z0, zs, dim=1)
        cos1 = F.cosine_similarity(z, zs, dim=1)
    # patch reference depth = median sensor depth per 14x18 patch (valid pixels)
    H, W = dep.shape[1:]
    ref = np.zeros((len(FR), 14, 18), np.float32)
    for f in range(len(FR)):
        for i in range(14):
            for j in range(18):
                blk = dep[f, i * H // 14:(i + 1) * H // 14, j * W // 18:(j + 1) * W // 18]
                blk = blk[blk > 0]
                ref[f, i, j] = np.median(blk) if blk.size > 0.2 * (H // 14) * (W // 18) else np.nan
    ok = ~np.isnan(ref)
    absrel = lambda d: float(np.mean(np.abs(d[ok] - ref[ok]) / ref[ok]))
    up = lambda a: np.stack([np.rot90(x, rk) for x in a])
    out = dict(rgb=np.stack([np.asarray(Image.fromarray(imgs[f]).resize((imgs.shape[2] // 2, imgs.shape[1] // 2)))
                             for f in FR]),
               dep=up(dep), rec=up(rec.numpy()), d0=up(d0.numpy()), d1=up(d1.numpy()), ref=up(ref),
               hist_all=p0[0].numpy(), hist_t_all=F.softmax(teacher.decode(zs[0].permute(1, 2, 0)), -1).detach().numpy(),
               ref0=ref[0], bins=BINS,
               cos0=float(cos0.mean()), cos1=float(cos1.mean()),
               ar_rec=absrel(rec.numpy()), ar_d0=absrel(d0.numpy()), ar_d1=absrel(d1.numpy()))
    np.savez_compressed(CACHE, **out)
    print("cached", {k: round(float(v), 3) for k, v in out.items() if np.ndim(v) == 0})


# ------------------------------------------------------------------ drawing helpers
def rbox(fig, x, y, w, h, fc, ec, lw=1.3, ls="-", r=0.008, z=1):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", transform=fig.transSubfigure,
                                  fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(fig, a, b, color=INK, lw=1.5, ls="-", rad=0.0, z=4, ms=11):
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transSubfigure, arrowstyle="-|>", mutation_scale=ms, color=color,
                                   lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def block(fig, x, y, w, h, title, sub, col, fc="white", frozen=False, fs=9.6):
    rbox(fig, x, y, w, h, fc, col, lw=1.6, z=2)
    fig.text(x + w / 2, y + h - 0.016, title, ha="center", va="top", fontsize=fs, weight="bold", color=col, zorder=5)
    if sub:
        fig.text(x + w / 2, y + 0.013, sub, ha="center", va="bottom", fontsize=8.6, color=INK, zorder=5,
                 linespacing=1.3)
    if frozen:
        fig.text(x + w - 0.006, y + h - 0.006, "❄", ha="right", va="top", fontsize=11, color="#4dabf7", zorder=6,
                 family="Segoe UI Symbol")


def badge(fig, x, y, n, col=RED):
    fig.add_artist(Circle((x, y), 0.0115, transform=fig.transSubfigure, fc=col, ec="white", lw=1.2, zorder=8))
    fig.text(x, y - 0.001, str(n), ha="center", va="center", fontsize=9.5, weight="bold", color="white", zorder=9)


def thumb(fig, rect, img, title=None, cmap=None, vmax=None, ec=INK, tcol=INK, note=None):
    a = fig.add_axes(rect)
    a.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=vmax, interpolation="nearest" if cmap else "antialiased")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(ec); sp.set_linewidth(1.4)
    if title:
        a.set_title(title, fontsize=8.6, color=tcol, pad=3, weight="bold")
    if note:
        a.text(0.5, -0.06, note, transform=a.transAxes, ha="center", va="top", fontsize=8.0, color=SOFT)
    return a


# ------------------------------------------------------------------ figure
def figure(d, fig):
    W_, H_ = 18.5, 10.4
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transSubfigure, fc="white", ec="none", zorder=-10))
    vmax = float(np.nanpercentile(d["dep"][0][d["dep"][0] > 0], 98))
    ar = d["rgb"].shape[1] / d["rgb"].shape[2]
    tw = 0.068
    th = tw * (W_ / H_) * ar
    A = 0.0045                                                                   # arrow gap
    fig.text(0.012, 0.978, "Where depth enters our model", fontsize=16, weight="bold", color=INK, va="top")
    fig.text(0.012, 0.947, "A frozen depth autoencoder is the teacher, its frozen decoder is the student's depth head, "
             "and the decoded depth decides who attends to whom and which views to read.  "
             "Depth is never an input: at test time the model gets RGB + poses only.\n"
             f"Images: test room {ROOM} (never used in training), first 3 frames; LiDAR is drawn only as a reference.",
             fontsize=10.2, color=SOFT, va="top")

    # ================= ROW A: stage 1 (training only) =================
    yA0, yA1 = 0.695, 0.915
    rbox(fig, 0.008, yA0, 0.598, yA1 - yA0, "#f6f7f9", GREY, lw=1.2, ls=(0, (4, 3)), r=0.012, z=0)
    fig.text(0.017, yA1 - 0.012, "STAGE 1  ·  TRAINING ROOMS ONLY  ·  autoencoder on privileged LiDAR depth",
             fontsize=9.8, weight="bold", color=GREY, va="top")
    ya = yA0 + 0.035
    yc = ya + th / 2
    thumb(fig, [0.02, ya, tw, th], np.where(d["dep"][0] > 0, d["dep"][0], np.nan), "sensor depth $D$", DCMAP, vmax)
    x = 0.02 + tw
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    bh = 0.105
    block(fig, x + 0.022, yc - bh / 2, 0.14, bh, "depth encoder $E^*$",
          "log-depth + valid mask, 14×14 patches\n→ 2 transformer blocks\n(edges, slopes, layering)", GREY, frozen=True)
    x += 0.022 + 0.14
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    g = np.random.default_rng(3)
    zx = x + 0.024
    for r in range(8):
        fig.add_artist(Rectangle((zx, yc - 0.045 + r * 0.0113), 0.015, 0.0095, transform=fig.transSubfigure,
                                 fc=plt.get_cmap("Greys")(0.25 + 0.6 * g.random()), ec="white", lw=0.5, zorder=3))
    fig.text(zx + 0.0075, yc + 0.052, "$z^*\\!\\in\\!\\mathbb{R}^{64}$", ha="center", fontsize=10, color=RED,
             weight="bold")
    fig.text(zx + 0.0075, yc - 0.06, "per patch", ha="center", va="top", fontsize=8.3, color=SOFT)
    ZSTAR = (zx + 0.0075, yc - 0.075)
    x = zx + 0.015
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - bh / 2, 0.10, bh, "decoder $D^*$", "MLP → 32 log-depth\nbins, 0.25–8 m", GREY,
          frozen=True)
    DTOP = (x + 0.022 + 0.05, yc - bh / 2)
    x += 0.022 + 0.10
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    thumb(fig, [x + 0.022, ya, tw, th], d["rec"][0], "AE output $D^*(E^*(D))$", DCMAP, vmax,
          note=f"abs-rel {d['ar_rec']:.3f}")
    x += 0.022 + tw
    fig.text(x + 0.012, yA1 - 0.05, "loss", fontsize=9, weight="bold", color=GREY, va="top")
    fig.text(x + 0.012, yA1 - 0.075, "CE(hist$(D)$, $D^*(z^*)$)\n+ variance term\n\nthen FROZEN:\na fixed target\ncannot collapse",
             fontsize=8.6, color=INK, va="top", linespacing=1.35)

    # key: where depth enters
    rbox(fig, 0.618, yA0, 0.374, yA1 - yA0, "#fff5f5", RED, lw=1.2, r=0.012, z=0)
    fig.text(0.628, yA1 - 0.012, "DEPTH ENTERS IN 5 PLACES", fontsize=9.8, weight="bold", color=RED, va="top")
    key = ["3D point $\\mathbf{p}_i$ and spread $\\sigma_i$ of every patch, from the decoded depth",
           "who may attend: other-view patches in the same 30 cm 3D cell, cost $O(kGm)$",
           "how much: prior $\\beta\\log P_{ij}$ (uncertain depth gives a flat prior)",
           "geometry code $g_i = \\psi(\\hat z_i) + \\gamma(\\mathbf{p}_i)$ enters the scene memory",
           "refined depth → visibility weights $w_v(x)$ + free-space carving"]
    for i, s in enumerate(key):
        yy = yA1 - 0.055 - i * 0.033
        badge(fig, 0.637, yy, i + 1)
        fig.text(0.652, yy, s, fontsize=9.1, color=INK, va="center")

    # ================= ROW B: predict depth from RGB =================
    yB0, yB1 = 0.43, 0.665
    fig.text(0.017, yB1, "STAGE 2  ·  OUR MODEL   (a) predict depth from RGB", fontsize=9.8, weight="bold",
             color=TEAL, va="top")
    yb = yB0 + 0.085
    yc = yb + th / 2
    for j in (2, 1, 0):
        thumb(fig, [0.02 + j * 0.008, yb + 0.02 - j * 0.02, tw, th], d["rgb"][j], ec=(BLUE, ORANGE, TEAL)[j])
    fig.text(0.02 + tw / 2 + 0.008, yb - 0.035, "$k$ frames $I_i$, poses $(R_i, C_i)$", ha="center", va="top",
             fontsize=8.6, color=SOFT)
    x = 0.02 + tw + 0.016
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - bh / 2, 0.085, bh, "DINOv2-S", "patch tokens $t_i$\n14×18 per frame", INK,
          frozen=True)
    x += 0.022 + 0.085
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - bh / 2, 0.11, bh, "image stream",
          "$s_i = W t_i + \\phi(\\mathrm{ray}_i)$\nsemantics + camera ray", TEAL, "#f0faf8")
    SX = (x + 0.022 + 0.055, yc - bh / 2)
    x += 0.022 + 0.11
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - bh / 2, 0.085, bh, "depth head", "$\\hat z_i = h_0(s_i)$\n$\\in\\mathbb{R}^{64}$",
          BLUE, "#eef3ff")
    ZHAT = (x + 0.022 + 0.0425, yc + bh / 2)
    x += 0.022 + 0.085
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - bh / 2, 0.085, bh, "$D^*$ (shared)", "same frozen\nweights as stage 1", GREY,
          frozen=True)
    arrow(fig, DTOP, (x + 0.022 + 0.0425, yc + bh / 2), color=GREY, lw=1.1, ls=(0, (2, 2)))
    x += 0.022 + 0.085
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    # histogram of a typical patch
    ref0 = d["ref0"]
    med = np.nanmedian(ref0)
    ii, jj = np.unravel_index(np.nanargmin(np.abs(ref0 - med) + 10 * np.isnan(ref0)), ref0.shape)
    a = fig.add_axes([x + 0.026, yb + 0.012, 0.09, th - 0.035])
    b = d["bins"]
    a.bar(np.arange(len(b)), d["hist_t_all"][ii, jj], color=FAINT, width=1.0, label="teacher")
    a.bar(np.arange(len(b)), d["hist_all"][ii, jj], color=BLUE, width=0.55, alpha=0.9, label="student")
    a.axvline(np.log(ref0[ii, jj] / b[0]) / np.log(b[1] / b[0]), color=INK, lw=0.9, ls=":")
    a.set_xticks([0, 15, 31], [f"{b[0]:.2g}", f"{b[15]:.2g}", f"{b[31]:.0f} m"], fontsize=7)
    a.set_yticks([]); a.tick_params(length=2)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.legend(fontsize=6.8, frameon=False, loc="upper left", handlelength=0.9, borderaxespad=0)
    a.set_title("one patch: $p_i(d)$  (: = LiDAR)", fontsize=8.4, color=INK, pad=3, weight="bold")
    fig.text(x + 0.026 + 0.045, yb - 0.022,
             "$\\mu_i = \\mathbb{E}[\\log d]$\n$\\mathbf{p}_i = C + e^{\\mu_i} r_i$,  $\\sigma_i = e^{\\mu_i}\\mathrm{std}[\\log d]$",
             ha="center", va="top", fontsize=9, color=INK, linespacing=1.5)
    PX = (x + 0.026 + 0.045, yb - 0.072)
    badge(fig, x + 0.02, yb + th + 0.0, 1)
    x += 0.026 + 0.09
    arrow(fig, (x + 0.006, yc), (x + 0.024, yc))
    thumb(fig, [x + 0.027, yb, tw, th], d["d0"][0], "student depth, from RGB", DCMAP, vmax, ec=BLUE, tcol=BLUE,
          note=f"abs-rel {d['ar_d0']:.2f} vs. LiDAR")
    x += 0.027 + tw
    # colour bar + data note
    ca = fig.add_axes([x + 0.03, yb + th - 0.012, 0.11, 0.011])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DCMAP, norm=plt.Normalize(0, vmax)), cax=ca, orientation="horizontal")
    cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_visible(False)
    cb.set_label("depth (m)", fontsize=7.5, color=SOFT, labelpad=1)
    fig.text(x + 0.03, yb + 0.005, "the distilled code $\\hat z$ reaches\n"
             f"cos$(\\hat z, z^*)$ = {d['cos0']:.2f} on this room", fontsize=8.4, color=RED, va="bottom",
             linespacing=1.4)

    # ================= ROW C: use the depth =================
    yC0, yC1 = 0.205, 0.40
    fig.text(0.017, yC1, "(b) use depth: mix views, remember, read any 3D point",
             fontsize=9.8, weight="bold", color=TEAL, va="top")
    yc = yC0 + 0.075
    ch = 0.135
    x0 = 0.02
    block(fig, x0, yc - ch / 2, 0.19, ch, "geometry-prior cross-view attention ×2",
          "$\\ell_{ij} = q_i^\\top k_j/\\sqrt{d} + \\beta\\log P_{ij}$\n"
          "$\\log P_{ij} = -\\frac{\\|\\mathbf{p}_i-\\mathbf{p}_j\\|^2}{2\\Sigma_{ij}} - \\frac{1}{2}\\log\\Sigma_{ij}$,"
          "  $\\Sigma_{ij} = \\sigma_i^2+\\sigma_j^2+c^2$\n"
          "$j$ = other-view patches in $\\mathbf{p}_i$'s 30 cm cell",
          RED, "#fdecee", fs=9.6)
    badge(fig, x0 + 0.006, yc + ch / 2 + 0.002, 2)
    badge(fig, x0 + 0.031, yc + ch / 2 + 0.002, 3)
    arrow(fig, SX, (x0 + 0.165, yc + ch / 2), color=TEAL, lw=1.4, rad=0.0)
    fig.text(SX[0] + 0.004, (SX[1] + yc + ch / 2) / 2 + 0.01, "$s_i$", fontsize=10, color=TEAL)
    arrow(fig, PX, (x0 + 0.185, yc + ch / 2), color=BLUE, lw=1.4, rad=0.05)
    fig.text(0.5 * (PX[0] + x0 + 0.185), 0.5 * (PX[1] + yc + ch / 2) + 0.012, "$\\mathbf{p}_i, \\sigma_i$",
             fontsize=10, color=BLUE)
    x = x0 + 0.19
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - ch / 2, 0.135, ch, "scene memory",
          "$h_i = W_f[\\,s_i ;\\, g_i\\,]$\n$g_i = \\psi(\\hat z_i) + \\gamma(\\mathbf{p}_i)$\n128 latents: read · think ×3 · write",
          VIOLET, "#f4f0ff", fs=9.6)
    badge(fig, x + 0.03, yc + ch / 2 + 0.002, 4)
    x += 0.022 + 0.135
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    block(fig, x + 0.022, yc - ch / 2, 0.085, ch, "depth head 2",
          "$\\hat z_i' = h(h_i, \\mathrm{mem})$\n→ $D^*$ → $p'_v(d)$", BLUE, "#eef3ff", fs=9.6)
    ZHAT2 = (x + 0.022 + 0.0425, yc + ch / 2)
    x += 0.022 + 0.085
    arrow(fig, (x + A, yc), (x + 0.02, yc))
    thumb(fig, [x + 0.023, yc - th / 2, tw, th], d["d1"][0], "refined depth", DCMAP, vmax, ec=VIOLET, tcol=VIOLET,
          note=f"abs-rel {d['ar_d1']:.2f}")
    badge(fig, x + 0.023 + tw, yc + th / 2 + 0.012, 5)
    x += 0.023 + tw
    arrow(fig, (x + 0.006, yc), (x + 0.024, yc), color=ORANGE, lw=1.8)
    xq = x + 0.027
    rbox(fig, xq, yc - ch / 2 - 0.01, 0.992 - xq, ch + 0.02, "#fff8f0", ORANGE, lw=1.4, r=0.01, z=1)
    fig.text(xq + 0.01, yc + ch / 2 - 0.002, "query any 3D point $x$: depth decides which views to trust",
             fontsize=9.6, weight="bold", color=ORANGE, va="top")
    fig.text(xq + 0.01, yc + ch / 2 - 0.03,
             "$w_v(x) = P_v(x$ is the visible surface$) + 0.05$\n"
             "$f(x) = \\frac{\\sum_v w_v f_v(x)}{\\sum_v w_v} + \\mathrm{gate}(n_x)\\cdot\\mathrm{memory}(x)$\n"
             "carving along each ray → surface / free evidence $(S, F)$\n"
             "occupancy$(x)$ = MLP$[\\,S, F, n_x, \\mathrm{memory}(x)\\,]$",
             fontsize=9.1, color=INK, va="top", linespacing=1.65)

    # distillation arrows: z* -> both student codes
    arrow(fig, ZSTAR, ZHAT, color=RED, lw=1.6, ls=(0, (4, 2)), rad=0.15)
    fig.text(ZHAT2[0], ZHAT2[1] + 0.006, "also distilled to $z^*$", fontsize=8.6, color=RED, weight="bold",
             ha="center", va="bottom")
    fig.text(ZSTAR[0] + 0.075, ZSTAR[1] - 0.03, "distil:  $1-\\cos(\\hat z, z^*)$", fontsize=9.5, color=RED,
             weight="bold", va="top")

    # ================= losses =================
    yl = 0.015
    rbox(fig, 0.008, yl, 0.984, 0.15, "#fbfbfc", "#dee2e6", lw=1.0, r=0.012, z=0)
    fig.text(0.018, yl + 0.137, "TRAINING LOSSES (stage 2, 200 training rooms)    "
             "$\\mathcal{L} = \\mathcal{L}_{depth} + \\mathcal{L}_{occ} + \\mathcal{L}_{BYOL} + 10\\,\\mathcal{L}_{keep}$",
             fontsize=10, weight="bold", color=INK, va="top")
    cols = [(RED, "$\\mathcal{L}_{depth} = \\frac{1}{2}[(1-\\cos(\\hat z, z^*)) + (1-\\cos(\\hat z', z^*))]$",
             "distil the frozen AE's 64-d code (not the 32-bin\nhistogram); the depth itself comes from $D^*$"),
            (ORANGE, "$\\mathcal{L}_{occ}$ = BCE on seen + near-hidden voxels",
             "hidden: in the scan, seen by no given view, within\n$\\rho$ = clip(0.1·diag, 0.6, 1.5) m of the seen surface"),
            (VIOLET, "$\\mathcal{L}_{BYOL} = 2 - 2\\cos(q(f_S(x)),\\ \\bar f_T(x))$",
             "student: the $k$ views $S$.  EMA teacher: $T = S$ + greedily the\nviews that see the asked near-hidden "
             "voxels (95%, ≤ 32)"),
            (TEAL, "$\\mathcal{L}_{keep} = \\|f - t\\|^2 / \\|t\\|^2$",
             "seen maps stay close to DINOv2\n(no drift of the frozen features)")]
    for i, (c, f, s) in enumerate(cols):
        xx = 0.018 + i * 0.245
        fig.add_artist(Rectangle((xx, yl + 0.012), 0.003, 0.092, transform=fig.transSubfigure, fc=c, ec="none"))
        fig.text(xx + 0.009, yl + 0.093, f, fontsize=9.4, color=c, va="top", weight="bold")
        fig.text(xx + 0.009, yl + 0.056, s, fontsize=8.4, color=INK, va="top", linespacing=1.4)
    return fig




# ------------------------------------------------------------------ BYOL panel (training room)
BYOL_ROOM = "40753679"
BYOL_S = (0, 1, 2)
BYOL_CACHE = ROOT / "results" / "fair_eval" / f"byol_teacher_{BYOL_ROOM}.npz"


def compute_byol():
    """Real near-hidden questions + teacher view set for one TRAINING room and student views S (the exact
    functions training uses: utils/hidden_targets.near_hidden_questions / teacher_views)."""
    import json
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(ROOT / "experiments"))
    from baseline_views import Plan
    from utils.hidden_targets import near_hidden_questions, near_radius, observed_by, teacher_views
    from utils.room import Room

    pack = ROOT / "data" / "processed" / "packs" / BYOL_ROOM
    assert json.loads((pack / "meta.json").read_text())["split"] == "Training"
    rm = Room(pack, "cpu", None)
    occ, free, ov, fv = rm.occ, rm.free, rm.occ_vis, rm.free_vis
    P = len(ov[0]) - 1
    S = np.array(BYOL_S)
    rad = near_radius(occ)
    pool = (observed_by(*ov, len(occ), range(P)), observed_by(*fv, len(free), range(P)))
    rng = np.random.default_rng(0)
    X, y, h, st = near_hidden_questions(occ, free, ov, fv, S, rad, 1024, rng, pool)
    ao, af = st.pop("asked_occ"), st.pop("asked_free")
    T = teacher_views(S, ov, fv, ao, af, len(occ), len(free))
    so = observed_by(*ov, len(occ), S)
    d = cKDTree(occ[so]).query(occ, distance_upper_bound=rad)[0]
    near_hid = ~so & pool[0] & (d <= rad)
    far_hid = ~so & pool[0] & (d > rad)
    cov_T = observed_by(*ov, len(occ), T)
    cov_o = (cov_T[ao].mean() if len(ao) else 1.0)
    cov_f = (observed_by(*fv, len(free), T)[af].mean() if len(af) else 1.0)
    pl = Plan(rm)
    Cw, Rw = rm.C.cpu().numpy(), rm.R.cpu().numpy()
    fwd = Rw[:, :, 2] - (Rw[:, :, 2] @ pl.up)[:, None] * pl.up
    b = pl.bo
    out = dict(occ2=pl.P2(occ[b]), seen=so[b], near=near_hid[b], far=far_hid[b], cam2=pl.P2(Cw),
               fwd2=pl.P2(fwd / np.linalg.norm(fwd, axis=1, keepdims=True)), S=S, T=T, rad=rad, lo=pl.lo, hi=pl.hi,
               ask2=pl.P2(X[h]), ask_y=y[h], n_near=int(near_hid.sum()), n_far=int(far_hid.sum()),
               cov=float((cov_o * len(ao) + cov_f * len(af)) / max(len(ao) + len(af), 1)), P=P)
    np.savez_compressed(BYOL_CACHE, **out)
    print("byol cached: |S|", len(S), "|T|", len(T), "rad", round(rad, 2), "cover", round(out["cov"], 3),
          "near", out["n_near"], "far", out["n_far"])


def byol_panel(fig, b):
    A = 0.004
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transSubfigure, fc="white", ec="none", zorder=-10))
    rbox(fig, 0.008, 0.03, 0.984, 0.93, "#f8f5ff", VIOLET, lw=1.4, r=0.012, z=0)
    fig.text(0.017, 0.925, "(c) TRAINING ONLY  ·  near-hidden BYOL: the student is never asked for the impossible",
             fontsize=10.5, weight="bold", color=VIOLET, va="top")
    # ---- map
    a = fig.add_axes([0.015, 0.06, 0.21, 0.78])
    o = b["occ2"]
    a.scatter(*o[~(b["seen"] | b["near"] | b["far"])].T, s=1.2, c="#e9ecef", lw=0)
    a.scatter(*o[b["far"]].T, s=1.6, c="#ced4da", lw=0)
    a.scatter(*o[b["near"]].T, s=2.2, c=ORANGE, lw=0, alpha=0.75)
    a.scatter(*o[b["seen"]].T, s=2.2, c=TEAL, lw=0)
    S, T = list(b["S"]), [t for t in b["T"] if t not in set(b["S"])]
    for ids, col, ms, L, al, z in ((T, VIOLET, 3.5, 0.3, 0.55, 5), (S, BLUE, 7.5, 0.55, 1.0, 7)):
        for i in ids:
            c, f = b["cam2"][i], b["fwd2"][i]
            a.plot(*c, marker="o", ms=ms, color=col, mec="white", mew=0.9, alpha=al, zorder=z)
            a.annotate("", c + L * f, c, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0 if col == BLUE else 0.9,
                                                         alpha=al), zorder=z)
    a.set_aspect("equal"); a.set_xlim(b["lo"][0], b["hi"][0]); a.set_ylim(b["lo"][1], b["hi"][1])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color("#dee2e6")
    a.set_title(f"training room {BYOL_ROOM}, top-down, k = {len(S)}", fontsize=8.6, color=INK, pad=3)
    # legend for map
    lx, ly = 0.232, 0.80
    items = [(TEAL, "o", "seen by the $k$ student views $S$"),
             (ORANGE, "o", f"near-hidden: unseen, within $\\rho$ = {float(b['rad']):.2f} m  → ASKED"),
             ("#ced4da", "o", "far-hidden: never asked (not inferable)"),
             (BLUE, ">", f"student cameras $S$ ({len(S)})"),
             (VIOLET, ">", f"teacher's extra cameras ({len(T)}), picked greedily")]
    for i, (c, m, t) in enumerate(items):
        yy = ly - i * 0.095
        fig.text(lx, yy, "●" if m == "o" else "➤", color=c, fontsize=10, va="center", family="Segoe UI Symbol")
        fig.text(lx + 0.012, yy, t, color=INK, fontsize=8.5, va="center")
    fig.text(lx, ly - 5 * 0.095 - 0.02,
             f"$|T|$ = {len(b['T'])} of {int(b['P'])} pool frames, covering {float(b['cov']):.0%}\nof the asked "
             f"near-hidden voxels; {int(b['n_far']):,} far voxels ignored",
             color=VIOLET, fontsize=8.5, va="top", weight="bold", linespacing=1.4)

    # ---- two branches
    x0, bw, bh = 0.47, 0.105, 0.2
    ys, yt = 0.60, 0.17
    block(fig, x0, ys, bw, bh, "student views $S$", "the $k$ given frames", BLUE, "#eef3ff", fs=9.2)
    block(fig, x0, yt, bw, bh, "teacher views $T$", "$S$ + greedy cover of\nthe asked hidden voxels", VIOLET,
          "#f4f0ff", fs=9.2)
    x1 = x0 + bw
    arrow(fig, (x1 + A, ys + bh / 2), (x1 + 0.02, ys + bh / 2))
    arrow(fig, (x1 + A, yt + bh / 2), (x1 + 0.02, yt + bh / 2))
    block(fig, x1 + 0.022, ys, 0.10, bh, "our model $\\theta$", "stages (a) + (b)", TEAL, "#f0faf8", fs=9.2)
    block(fig, x1 + 0.022, yt, 0.10, bh, "EMA model $\\bar\\theta$", "no gradient", GREY, "white", fs=9.2)
    fig.text(x1 + 0.08, (ys + yt + bh) / 2 + 0.015,
             "$\\bar\\theta \\leftarrow \\tau\\bar\\theta + (1-\\tau)\\theta$", ha="center", va="center", fontsize=9,
             color=GREY)
    fig.text(x1 + 0.08, (ys + yt + bh) / 2 - 0.05, "$\\tau$: 0.996 → 1 (cosine)", ha="center", va="center",
             fontsize=8, color=GREY)
    arrow(fig, (x1 + 0.03, ys - 0.005), (x1 + 0.03, yt + bh + 0.005), color=GREY, lw=1.1, ls=(0, (3, 2)))
    x2 = x1 + 0.022 + 0.10
    arrow(fig, (x2 + A, ys + bh / 2), (x2 + 0.02, ys + bh / 2))
    arrow(fig, (x2 + A, yt + bh / 2), (x2 + 0.02, yt + bh / 2))
    block(fig, x2 + 0.022, ys, 0.085, bh, "$f_S(x)$ → $q$", "predictor MLP", TEAL, "#f0faf8", fs=9.2)
    block(fig, x2 + 0.022, yt, 0.085, bh, "$\\bar f_T(x)$", "stop-grad target", GREY, "white", fs=9.2)
    fig.text(x2 + 0.064, (ys + yt + bh) / 2, "same query\npoints $x$", ha="center", va="center", fontsize=8.4,
             color=ORANGE, weight="bold", linespacing=1.3)
    x3 = x2 + 0.022 + 0.085
    arrow(fig, (x3 + A, ys + bh / 2), (x3 + 0.024, (ys + yt + bh) / 2 + 0.03), color=TEAL)
    arrow(fig, (x3 + A, yt + bh / 2), (x3 + 0.024, (ys + yt + bh) / 2 - 0.03), color=GREY)
    xl = x3 + 0.027
    rbox(fig, xl, (ys + yt + bh) / 2 - 0.13, 0.12, 0.26, "white", VIOLET, lw=1.6, z=2)
    fig.text(xl + 0.06, (ys + yt + bh) / 2 + 0.06, "$2 - 2\\cos(q(f_S), \\bar f_T)$", ha="center", va="center",
             fontsize=10, color=VIOLET, weight="bold", zorder=5)
    fig.text(xl + 0.06, (ys + yt + bh) / 2 - 0.045, "at seen + near-hidden $x$\n(+ BCE occupancy on them)",
             ha="center", va="center", fontsize=8.2, color=INK, zorder=5, linespacing=1.3)
    # why
    fig.text(0.47, 0.06, "Minimiser: $q(f_S(x)) \\to \\mathbb{E}[\\bar f_T(x)\\,|\\,S]$, the best prediction from what $S$ "
             "shows.\n"
             "Every asked voxel lies within $\\rho$ of the seen surface, and $T$ holds views that really see it, so "
             "the target is reachable: no hallucination, no far rooms.", fontsize=8.3, color=SOFT, va="bottom",
             style="italic")


def main():
    if "--refresh" in sys.argv or not CACHE.exists():
        compute()
    if "--refresh" in sys.argv or not BYOL_CACHE.exists():
        compute_byol()
    d = dict(np.load(CACHE, allow_pickle=True))
    plt.rcParams.update({"font.family": "Segoe UI", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(18.5, 10.4 + 3.6))
    top, bot = fig.subfigures(2, 1, height_ratios=[10.4, 3.6], hspace=0)
    figure(d, top)
    byol_panel(bot, dict(np.load(BYOL_CACHE, allow_pickle=True)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=170)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("wrote", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
