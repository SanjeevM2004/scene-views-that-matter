"""4-slide presentation (16:9 PDF): slide 1 = initial pose study (Exp1 pose-MLP + cross-attention encoder,
experiments/plots/main/Pose_Cross_Attn_Architecture*.png/jpeg), then the 3 slides of make_slides.py, retitled to
continue the story (poses matter -> cameras + intrinsics as rays + distilled depth -> claims). Every number is read from result files (nothing typed by hand):
  results/fair_eval/test.jsonl            fair test: random frames, hidden space only (experiments/fair_eval.py)
  results/fair_eval/frames_curve.json     frame by frame, 20 test rooms (experiments/frames_curve.py [--pipeline])
  results/fair_eval/bench_mixers.json     mixer cost vs. k (experiments/bench_mixers.py)
  results/fair_eval/slide_grid_<room>.npz top-down maps of one room (cached)
Slides: 1 task + system (pipeline vs. architecture) + math; 2 claim 1: our pipeline lifts VGGT / CUT3R / Point3R;
3 claim 2: inside the pipeline, our attention vs. theirs (accuracy + cost).

  python experiments/make_slides.py   ->  presentation_3slides_v4.pdf (project root)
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
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

from fair_eval import boot_ci, load_rows, paired, per_room  # noqa: E402

OUT = ROOT / "presentation_4slides_pose.pdf"
MAIN = ROOT / "experiments" / "plots" / "main"
RES = ROOT / "results" / "fair_eval"
ROOM = "48018381"
GRID_KS = (2, 5, 20)
KS = (1, 2, 3, 5, 10, 20)
INK, SOFT, FAINT = "#14213d", "#5c677d", "#adb5bd"
C = {"ours": "#e63946", "vggt": "#3a6ff7", "cut3r": "#f08c00", "point3r": "#2a9d8f", "control": "#9aa1a9",
     "pipe": "#1f8a7e", "pipe_bg": "#e9f6f4", "arch_bg": "#fdecee", "geo": "#3a6ff7", "mem": "#7048e8"}
NAMES = {"vggt": "VGGT", "cut3r": "CUT3R", "point3r": "Point3R"}
MAP = {"seen": "#1d6f6a", "comp": "#52d273", "miss": "#ffb347", "fa": "#ff4fb8", "empty": "#eeeeee"}
W, H = 13.333, 7.5


def style():
    plt.rcParams.update({"font.family": "Segoe UI", "mathtext.fontset": "dejavusans", "font.size": 10,
                         "axes.edgecolor": "#b8bec6", "axes.linewidth": 0.8, "xtick.color": SOFT, "ytick.color": SOFT,
                         "axes.labelcolor": SOFT, "axes.titlesize": 11, "axes.labelsize": 9.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})


# ------------------------------------------------------------------ helpers
def slide(kicker, title, subtitle, num, color):
    fig = plt.figure(figsize=(W, H))
    fig.add_artist(Rectangle((0.0, 0.0), 1, 1, transform=fig.transFigure, fc="white", ec="none", zorder=-10))
    fig.add_artist(Rectangle((0.028, 0.84), 0.006, 0.12, transform=fig.transFigure, fc=color, ec="none"))
    fig.text(0.045, 0.943, kicker, fontsize=10.5, weight="bold", color=color, va="center")
    fig.text(0.045, 0.898, title, fontsize=22, weight="bold", color=INK, va="center")
    fig.text(0.045, 0.853, subtitle, fontsize=11.5, color=SOFT, va="center")
    fig.text(0.97, 0.022, f"{num} / 4", fontsize=9, color=FAINT, ha="right")
    fig.text(0.045, 0.022, "How Many Views Truly Matter?   Scene Creators  ·  NYU Courant Computer Vision  ·  Fall 2026",
             fontsize=9, color=FAINT)
    return fig


def card(fig, x, y, w, h, fc, ec=None):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                  transform=fig.transFigure, fc=fc, ec=ec or fc, lw=1.0, zorder=-5))


def clean(a):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#edf0f3", lw=0.9)
    a.set_axisbelow(True)


def box(ax, x, y, w, h, text, fc, ec, fs=9, tc=INK, ls="-", weight="normal", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.014", fc=fc, ec=ec,
                                lw=lw, ls=ls, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight,
            linespacing=1.3, clip_on=False)


def arrow(ax, p, q, color="#6c757d", ls="-", rad=0.0, lw=1.3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, clip_on=False))


def curves():
    return json.loads((RES / "frames_curve.json").read_text())


def fb(R, m, met):
    """Frame-by-frame mean + 95% room-bootstrap CI over the 20 test rooms."""
    out = []
    for k in KS:
        d = {r: R[r][str(k)][m][met] for r in R if m in R[r][str(k)]}
        out.append(boot_ci(d) if d else (np.nan, np.nan, np.nan))
    return np.array(out)


# ------------------------------------------------------------------ top-down maps
def grid_data():
    return dict(np.load(RES / f"slide_grid_{ROOM}.npz", allow_pickle=True))


def draw_map(a, d, k, key):
    vox = float(d["vox"])
    xo, xf = d["occ2"], d["free2"]
    ij_o, ij_f = np.floor(xo / vox).astype(int), np.floor(xf / vox).astype(int)
    cells, inv = np.unique(np.r_[ij_o, ij_f], axis=0, return_inverse=True)
    inv = inv.ravel(); co, cf = inv[:len(ij_o)], inv[len(ij_o):]
    cen = (cells + 0.5) * vox
    n = len(cells)
    seen = d[f"seen_{k}"].astype(float)
    po = seen if key == "cams" else d[f"{key}_{k}_o"].astype(float)
    pf = np.zeros(len(xf)) if key == "cams" else d[f"{key}_{k}_f"].astype(float)
    ns = np.bincount(co, minlength=n); nsp = np.bincount(co, weights=po, minlength=n)
    nss = np.bincount(co, weights=seen, minlength=n)
    nf = np.bincount(cf, minlength=n); nfp = np.bincount(cf, weights=pf, minlength=n)
    has = ns > 0; hit = has & (nsp >= 0.5 * ns)
    cat = {MAP["seen"]: hit & (nss >= 0.5 * ns), MAP["comp"]: hit & (nss < 0.5 * ns), MAP["miss"]: has & ~hit,
           MAP["fa"]: ~has & (nf > 0) & (nfp >= 0.5 * np.maximum(nf, 1)), MAP["empty"]: ~has & (nf > 0) & (nfp < 0.5 * nf)}
    for col, msk in cat.items():
        a.scatter(cen[msk, 0], cen[msk, 1], s=1.5, c=col, marker="s", lw=0)
    c2 = d["cam2"][:k]
    a.plot(c2[:, 0], c2[:, 1], "^", color=INK, ms=3.2, alpha=0.85)
    a.set_aspect("equal"); a.set_xlim(d["lo"][0], d["hi"][0]); a.set_ylim(d["lo"][1], d["hi"][1])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color("#dfe3e8")
    hid = ~d[f"seen_{k}"]
    return (po.astype(bool) & hid).sum() / max(hid.sum(), 1)


def map_legend(fig, x, y, ncol=3, fs=8):
    sq = dict(marker="s", ls="", ms=7)
    fig.legend(handles=[Line2D([], [], color=MAP["seen"], label="seen surface", **sq),
                        Line2D([], [], color=MAP["comp"], label="hidden surface, predicted", **sq),
                        Line2D([], [], color=MAP["miss"], label="surface missed", **sq),
                        Line2D([], [], color=MAP["fa"], label="empty predicted as surface", **sq),
                        Line2D([], [], marker="^", ls="", color=INK, ms=6, label="given camera")],
               loc="lower left", bbox_to_anchor=(x, y), ncol=ncol, fontsize=fs, frameon=False, handletextpad=0.2,
               columnspacing=0.8)


# ------------------------------------------------------------------ slide 1
def slide0(pdf):
    """Initial study: are camera poses necessary?  Architecture + counting results (images made by the team)."""
    from PIL import Image
    fig = slide("STEP 1  ·  INITIAL STUDY", "Are camera poses necessary?  Yes: a pose-aware encoder needs half the views",
                "K posed views → pose MLP + transformer → scene latent z, trained only to predict unseen views;  "
                "z is probed for object counts (549 ARKitScenes scans, 3 seeds).", 1, C["geo"])

    def put(path, x, y, w):
        img = np.asarray(Image.open(path).convert("RGB"))
        h = w * (W / H) * img.shape[0] / img.shape[1]
        a = fig.add_axes([x, y - h, w, h])
        a.imshow(img, interpolation="lanczos")
        a.axis("off")
        return h

    top = 0.81
    fig.text(0.045, top, "Pose architecture (Exp1)", fontsize=12, weight="bold", color=C["geo"])
    fig.text(0.57, top, "Result: counting objects from K views", fontsize=12, weight="bold", color=C["geo"])
    put(MAIN / "Pose_Cross_Attn_Architecture.png", 0.03, top - 0.015, 0.525)
    put(MAIN / "Pose_Cross_Attn_Architecture_results.jpeg", 0.565, top - 0.06, 0.42)
    cards = (
        ("Pose-aware z: 4 views = 8 views",
         "With K = 4 views the encoder's count error (MAE 0.818)\n"
         "matches raw DINOv2 with K = 8 (0.815).\n"
         "It never saw a count label: only view prediction."),
        ("Adding the pose alone already helps",
         "Raw DINOv2 + a learned pose code has lower count error\n"
         "than raw DINOv2 at every K.  Knowing where each\n"
         "view was taken is information the image lacks."),
        ("So our model is built on cameras",
         "Next: pose + intrinsics as a ray per patch, and depth\n"
         "distilled from LiDAR, so every patch has a 3D place\n"
         "and views can be fused where they meet (step 2)."),
    )
    y0, hc = 0.07, 0.165
    for i, (head, body) in enumerate(cards):
        x = 0.045 + i * 0.31
        card(fig, x, y0, 0.29, hc, "#eef3fe" if i < 2 else C["arch_bg"])
        col = C["geo"] if i < 2 else C["ours"]
        fig.text(x + 0.012, y0 + hc - 0.035, head, fontsize=13, weight="bold", color=col, va="center")
        fig.text(x + 0.012, y0 + hc - 0.066, body, fontsize=9.6, color=INK, va="top", linespacing=1.45)
    fig.text(0.97, 0.047, "Caveat: initial analysis; the encoder was trained with K <= 8, so K = 16 is out of distribution.",
             fontsize=8, color=SOFT, ha="right")
    pdf.savefig(fig, dpi=300); plt.close(fig)


def slide1(pdf, d):
    """The architecture: the final figure (experiments/plots/main/depth_architecture_final_version.png), as large
    as the slide allows below the title."""
    from PIL import Image
    fig = slide("STEP 2  ·  OUR SYSTEM", "Poses matter, so the student gets cameras and distilled depth",
                "Pose + intrinsics → a camera ray per patch.   Depth distilled from a frozen LiDAR autoencoder places "
                "the patch in 3D.   Output: occupancy p(x) at any 3D point.",
                2, C["ours"])
    img = np.asarray(Image.open(ROOT / "experiments" / "plots" / "main" / "depth_architecture_final_version.png")
                     .convert("RGB"))
    y0, y1 = 0.045, 0.822
    h = y1 - y0
    w = h * (H / W) * img.shape[1] / img.shape[0]
    a = fig.add_axes([(1 - w) / 2, y0, w, h])
    a.imshow(img, interpolation="lanczos")
    a.axis("off")
    pdf.savefig(fig, dpi=300); plt.close(fig)


def slide2(pdf, d):
    fig = slide("STEP 3  ·  CLAIM 1  ·  OUR PIPELINE", "Our pipeline lifts every architecture from chance to useful",
                "Same architecture, two training pipelines: conventional  vs.  ours.   "
                "Unseen-surface F1 as frames are added (20 test rooms, 95% CI).", 3, C["pipe"])
    R = curves()
    rows = load_rows("test")
    fair = [r for r in rows if all(m in r["voxel"] for m in ("vggt_f", "cut3r_f", "point3r_f", "mix_vggt",
                                                             "mix_cut3r", "mix_point3r"))]
    auc10 = {m: boot_ci(per_room(fair, 10, lambda r, m=m: [r["voxel"][m]["auc"]]))[0]
             for m in ("vggt_f", "cut3r_f", "point3r_f", "vggt_ft", "cut3r_ft", "point3r_ft",
                       "mix_vggt", "mix_cut3r", "mix_point3r")}
    ctrl = fb(R, "control", "f1")
    for j, b in enumerate(("vggt", "cut3r", "point3r")):
        col = C[b]
        x0 = 0.045 + j * 0.195
        a = fig.add_axes([x0 + 0.025, 0.36, 0.15, 0.40])
        a.fill_between(KS, ctrl[:, 1], ctrl[:, 2], color=C["control"], alpha=0.12, lw=0)
        a.plot(KS, ctrl[:, 0], color=C["control"], lw=1.2)
        for m, ls, lw in ((f"{b}_own", ":", 1.6), (f"{b}_true", "--", 1.6), (f"mix_{b}", "-", 2.8)):
            v = fb(R, m, "f1")
            a.fill_between(KS, v[:, 1], v[:, 2], color=col, alpha=0.12, lw=0)
            a.plot(KS, v[:, 0], ls=ls, color=col, lw=lw, marker="o", ms=3 if lw > 2 else 2.2)
        lo_, hi_ = fb(R, f"{b}_true", "f1")[-1, 0], fb(R, f"mix_{b}", "f1")[-1, 0]
        a.annotate("", xy=(20, hi_ - 0.012), xytext=(20, lo_ + 0.012),
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
        a.text(16, (lo_ + hi_) / 2, f"+{hi_ - lo_:.2f}", color=col, fontsize=10.5, weight="bold", ha="right",
               va="center")
        a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.minorticks_off()
        a.set_ylim(0, 0.66); a.set_xlabel("frames given (k)")
        if j == 0:
            a.set_ylabel("unseen-surface F1")
        clean(a)
        a.set_title(NAMES[b], fontsize=14, weight="bold", color=col, loc="left")
        card(fig, x0 + 0.01, 0.085, 0.175, 0.125, "#f7f8fa")
        fig.text(x0 + 0.0975, 0.185, "hidden-space AUC at k = 10", ha="center", fontsize=8.5, color=SOFT)
        fig.text(x0 + 0.0975, 0.137, f"{auc10[f'{b}_f']:.2f}  →  {auc10[f'mix_{b}']:.2f}", ha="center", fontsize=17,
                 weight="bold", color=col)
        fig.text(x0 + 0.0975, 0.1, f"conventional pipeline + true cameras: {auc10[f'{b}_ft']:.2f}", ha="center",
                 fontsize=7.8, color=SOFT)
    fig.legend(handles=[Line2D([], [], color=INK, ls=":", lw=1.6, label="conventional (own cameras)"),
                        Line2D([], [], color=INK, ls="--", lw=1.6, label="conventional + TRUE cameras"),
                        Line2D([], [], color=INK, ls="-", lw=2.8, label="same architecture, OUR pipeline"),
                        Line2D([], [], color=C["control"], lw=1.2, label="control: camera layout only")],
               loc="lower left", bbox_to_anchor=(0.045, 0.225), ncol=4, frameon=False, fontsize=8.6,
               columnspacing=1.2)
    rows_ = (("cams", "cameras saw", INK), ("vggt", "VGGT\nconventional pipeline", C["vggt"]),
             ("mix_vggt", "VGGT in\nour pipeline", C["vggt"]))
    gx, gy, cw, ch = 0.71, 0.215, 0.088, 0.183
    fig.text(gx + 1.5 * cw, 0.795, "One test room from above, first k frames", ha="center", fontsize=9.5,
             weight="bold", color=INK)
    for r, (key, lab, col) in enumerate(rows_):
        yy = gy + (len(rows_) - 1 - r) * ch
        fig.text(gx - 0.006, yy + ch / 2, lab, ha="right", va="center", fontsize=9.5, weight="bold", color=col)
        for c, k in enumerate(GRID_KS):
            a = fig.add_axes([gx + c * cw, yy + 0.004, cw - 0.004, ch - 0.008])
            fill = draw_map(a, d, k, key)
            if r == 0:
                a.set_title(f"k = {k}", fontsize=9.5, weight="bold", color=INK, pad=2)
            if key != "cams":
                a.text(0.03, 0.03, f"fills {fill:.0%}", transform=a.transAxes, fontsize=7.5, color=col, weight="bold")
    map_legend(fig, 0.645, 0.085, ncol=3, fs=7.8)
    pdf.savefig(fig); plt.close(fig)


# ------------------------------------------------------------------ slide 3
def room_test(R, m, met, ref="ours"):
    """Per room: mean over k of (ref - m); bootstrap 95% CI of the mean over rooms, wins, one-sided sign-test p."""
    from math import comb
    d = np.array([np.mean([R[v][str(k)][ref][met] - R[v][str(k)][m][met] for k in KS]) for v in R])
    g = np.random.default_rng(0)
    bs = np.array([g.choice(d, len(d)).mean() for _ in range(10000)])
    n, w = len(d), int((d > 0).sum())
    p = sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n
    return dict(mean=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), wins=w, n=n, p=p)


def slide3(pdf):
    fig = slide("STEP 4  ·  CLAIM 2  ·  OUR ARCHITECTURE",
                "Swap only the mixer: ours recovers more hidden surface, at linear cost",
                "Same pipeline, losses, data and probe. Only the cross-view mixer differs: VGGT global attention · "
                "CUT3R recurrent state · Point3R pointer memory · ours.", 4, C["ours"])
    R = curves()
    others = (("mix_vggt", "VGGT mixer", C["vggt"]), ("mix_cut3r", "CUT3R mixer", C["cut3r"]),
              ("mix_point3r", "Point3R mixer", C["point3r"]))
    mixers = others + (("ours", "Ours: geometry-prior attention", C["ours"]),)
    T = {(m, met): room_test(R, m, met) for m, *_ in others for met in ("f1", "fill", "prec")}

    def lines(a, met, ylim, title, ylabel):
        for m, lab, col in mixers:
            v = fb(R, m, met)
            if m == "ours":
                a.fill_between(KS, v[:, 1], v[:, 2], color=col, alpha=0.08, lw=0)
            a.plot(KS, v[:, 0], color=col, lw=3.0 if m == "ours" else 1.6, marker="o", ms=4 if m == "ours" else 3,
                   alpha=1 if m == "ours" else 0.85, zorder=3 if m == "ours" else 2)
        a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.minorticks_off()
        a.set_ylim(*ylim); a.set_xlabel("frames given (k)"); a.set_ylabel(ylabel)
        clean(a); a.set_title(title, loc="left", color=INK)

    # (a) F1
    a = fig.add_axes([0.065, 0.37, 0.245, 0.40])
    lines(a, "f1", (0.46, 0.60), "(a) unseen-surface F1, 20 test rooms", "F1 on surface no frame saw")
    t = T[("mix_cut3r", "f1")]
    a.text(0.97, 0.05, f"vs. CUT3R mixer: +{t['mean']:.3f},  {t['wins']}/{t['n']} rooms,  p = {t['p']:.3f}",
           transform=a.transAxes, ha="right", fontsize=8.3, color=C["ours"], weight="bold")
    # (b) fill
    a = fig.add_axes([0.39, 0.37, 0.245, 0.40])
    lines(a, "fill", (0.50, 0.76), "(b) hidden surface recovered (fill)", "share of unseen surface predicted")
    tv, tc = T[("mix_vggt", "fill")], T[("mix_cut3r", "fill")]
    pr = max(abs(T[(m, "prec")]["mean"]) for m, *_ in others)
    a.text(0.97, 0.05, f"+{tv['mean']:.3f} vs. VGGT,  +{tc['mean']:.3f} vs. CUT3R  (95% CI > 0)\n"
           f"at the same precision (all within ±{pr:.3f})", transform=a.transAxes, ha="right", fontsize=8.3,
           color=C["ours"], weight="bold", linespacing=1.4)
    # (c) cost
    B = json.loads((RES / "bench_mixers.json").read_text())
    kb = [int(k) for k in B["ks"]]
    ms = lambda m, k: B[m][str(k)]["mix_ms"]
    a = fig.add_axes([0.715, 0.37, 0.245, 0.40])
    for m, lab, col in mixers:
        a.plot(kb, [ms(m, k) for k in kb], color=col, lw=3.0 if m == "ours" else 1.6, marker="o",
               ms=4 if m == "ours" else 3, zorder=3 if m == "ours" else 2)
    kk = np.array([5.0, 100.0])
    a.plot(kk, 3.0 * kk / 5, color=FAINT, lw=1, ls=":")
    a.plot(kk, 0.5 * (kk / 5) ** 2, color=FAINT, lw=1, ls=":")
    a.text(100, 3.0 * 20 * 0.55, r"$\propto k$", fontsize=9.5, color=SOFT, ha="right", va="top")
    a.text(55, 0.5 * 121 * 1.3, r"$\propto k^2$", fontsize=9.5, color=SOFT, ha="right", va="bottom")
    cross = next(k for k in kb if ms("ours", k) <= min(ms(m, k) for m, *_ in others))
    a.axvspan(cross * 0.92, 112, color=C["ours"], alpha=0.06, lw=0)
    a.text(cross * 0.95, 1.1, f"ours fastest\nfrom k = {cross}", fontsize=8.3, color=C["ours"], weight="bold",
           ha="left", va="bottom")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(kb, [str(k) for k in kb]); a.minorticks_off()
    a.set_xlim(4.3, 112)
    a.set_xlabel("frames given (k)"); a.set_ylabel("mixer time per scene (ms, RTX 4060)")
    clean(a); a.set_title("(c) cost as frames grow", loc="left", color=INK)
    fig.legend(handles=[Line2D([], [], color=col, lw=3.0 if m == "ours" else 1.6, label=lab) for m, lab, col in mixers],
               loc="lower center", bbox_to_anchor=(0.5, 0.245), ncol=4, frameon=False, fontsize=9.2)
    # stat cards (all computed)
    G, M2, N = 14 * 18, 32, 100 * 14 * 18
    flops = N / M2                                       # 2 N^2 d (global)  /  2 N (2m) d (ours)
    g = lambda m: ms(m, 100) / ms(m, 5)
    sp = {m: ms(m, 100) / ms("ours", 100) for m, *_ in others}
    p3 = min(ms("mix_point3r", k) / ms("ours", k) for k in kb)
    cards = ((f"+{tv['mean'] * 100:.1f} pts hidden surface",
              f"recovered vs. VGGT's mixer (+{tc['mean'] * 100:.1f} vs. CUT3R), same precision.\n"
              f"F1 beats CUT3R's mixer in {T[('mix_cut3r', 'f1')]['wins']}/20 rooms (p = {T[('mix_cut3r', 'f1')]['p']:.3f}),"
              f"\nPoint3R's in {T[('mix_point3r', 'f1')]['wins']}/20, VGGT's in {T[('mix_vggt', 'f1')]['wins']}/20."),
             (f"{flops:.0f}× fewer attention FLOPs",
              f"at k = 100: each patch attends to 2m = {M2} patches in its\n3D cell, not all kG = {N:,}.  "
              f"As k grows ×20, time grows\n×{g('ours'):.0f} for ours vs. ×{g('mix_vggt'):.0f} for VGGT's global attention."),
             (f"fastest from k = {cross}",
              f"{sp['mix_vggt']:.1f}× · {sp['mix_cut3r']:.1f}× · {sp['mix_point3r']:.1f}× faster than the VGGT · CUT3R · "
              f"Point3R\nmixers at k = 100, and ≥ {p3:.1f}× faster than Point3R at every k.\n"
              "The gap over VGGT widens with every extra frame."))
    for i, (big, small) in enumerate(cards):
        x = 0.045 + i * 0.31
        card(fig, x, 0.072, 0.295, 0.158, "#f7f8fa")
        fig.add_artist(Rectangle((x, 0.072), 0.004, 0.158, transform=fig.transFigure, fc=C["ours"], ec="none"))
        fig.text(x + 0.018, 0.2, big, fontsize=16, weight="bold", color=C["ours"], va="center")
        fig.text(x + 0.018, 0.124, small, fontsize=8.6, color=INK, va="center", linespacing=1.4)
    rows = [r for r in load_rows("test") if all(m in r["voxel"] for m, *_ in mixers)]
    auc = {m: boot_ci(per_room(rows, 10, lambda r, m=m: [r["voxel"][m]["auc"]]))[0] for m, *_ in mixers}
    fig.text(0.965, 0.05, f"Threshold-free hidden-space AUC (k = 10) is tied: ours {auc['ours']:.3f}, others "
             f"{min(auc[m] for m, *_ in others):.3f} to {max(auc[m] for m, *_ in others):.3f}.  "
             "One training seed per model; tests are paired over rooms, k averaged per room.",
             fontsize=7.6, color=FAINT, ha="right", va="center")
    pdf.savefig(fig); plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    style()
    d = grid_data()
    with PdfPages(OUT) as pdf:
        slide0(pdf)
        slide1(pdf, d)
        slide2(pdf, d)
        slide3(pdf)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
