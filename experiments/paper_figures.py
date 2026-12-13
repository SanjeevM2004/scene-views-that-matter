"""Figures of the WACV-style paper (vector PDF, sized for a 6.875 in text width / 3.25 in column).

  fig_teaser     one test room from above: input frames + what the k cameras saw / VGGT, conventional pipeline /
                 VGGT in our pipeline / ours, k = 2, 5, 20
  fig_claim1     claim 1: unseen-surface F1 vs. k for VGGT, CUT3R, Point3R, conventional vs. our pipeline (protocol A)
                 + threshold-free AUC on held-out views (protocol B)
  fig_claim2     claim 2: same pipeline, only the mixer differs: F1, fill, AUC (protocol A) and mixer time vs. k
  fig_ablation   ablation ladder: F1 and AUC vs. k (protocol A)
  fig_byol       the near-hidden teacher selection on a real training room (standalone panel)

  python experiments/paper_figures.py      ->  experiments/plots/paper/*.pdf (+ .png previews)
"""
from __future__ import annotations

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

FE = ROOT / "results" / "fair_eval"
OUT = ROOT / "experiments" / "plots" / "paper"
KS = (1, 2, 3, 5, 10, 20)
C = {"ours": "#d62839", "vggt": "#2f6fdf", "cut3r": "#e8890c", "point3r": "#1f9e89", "control": "#8d96a0",
     "ink": "#1b2333", "soft": "#5c677d", "grid": "#e9ecef"}
NAMES = {"vggt": "VGGT", "cut3r": "CUT3R", "point3r": "Point3R"}


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
                         "axes.edgecolor": "#9aa1a9", "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def boot(v, n=4000, seed=0):
    v = np.asarray(v, float)
    g = np.random.default_rng(seed)
    bs = v[g.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def curve(R, m, met, ks=KS):
    out = []
    for k in ks:
        v = [R[r][str(k)][m][met] for r in R if m in R[r][str(k)]]
        out.append(boot(v) if v else (np.nan,) * 3)
    return np.array(out)


def logx(a, ks=KS):
    a.set_xscale("log"); a.set_xticks(ks, [str(k) for k in ks]); a.minorticks_off()
    a.grid(axis="y", color=C["grid"], lw=0.6); a.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ------------------------------------------------------------------ teaser
def fig_teaser():
    from make_slides import MAP, draw_map, grid_data
    d = grid_data()
    imgs = np.load(FE / "arch_fig_48018381.npz", allow_pickle=True)["imgs"]
    fig = plt.figure(figsize=(6.875, 2.55))
    cols = (("cams", "What the $k$ cameras saw", C["ink"]), ("vggt", "VGGT, conventional pipeline", C["vggt"]),
            ("mix_vggt", "VGGT, our pipeline", C["vggt"]), ("ours", "Ours (our pipeline)", C["ours"]))
    x0, w_img = 0.005, 0.15
    for j in range(3):
        a = fig.add_axes([x0 + 0.012 * j, 0.50 - 0.17 * j, w_img, 0.42])
        a.imshow(imgs[j]); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("white"); sp.set_linewidth(1.2)
    fig.text(x0 + 0.09, 0.08, "input: posed RGB frames\n(ARKitScenes, test room)", ha="center", va="top", fontsize=6.6,
             color=C["soft"], linespacing=1.2)
    gx, cw, rh = 0.215, 0.195, 0.29
    for c, (key, title, col) in enumerate(cols):
        fig.text(gx + c * cw + cw / 2, 0.965, title, ha="center", va="top", fontsize=7.4, color=col, weight="bold")
        for r, k in enumerate((2, 5, 20)):
            a = fig.add_axes([gx + c * cw, 0.64 - r * (rh + 0.005), cw - 0.006, rh])
            fill = draw_map(a, d, k, key)
            for coll in a.collections:
                coll.set_sizes([0.35])
            for ln in a.lines:
                ln.set_markersize(1.8)
            if c == 0:
                a.text(-0.04, 0.5, f"$k$={k}", transform=a.transAxes, rotation=90, ha="right", va="center",
                       fontsize=7.2, color=C["ink"])
            if key != "cams":
                a.text(0.97, 0.04, f"fills {fill:.0%}", transform=a.transAxes, ha="right", fontsize=6.2, color=col,
                       weight="bold")
    sq = dict(marker="s", ls="", ms=4.5)
    fig.legend(handles=[Line2D([], [], color=MAP["seen"], label="seen surface", **sq),
                        Line2D([], [], color=MAP["comp"], label="hidden surface, predicted", **sq),
                        Line2D([], [], color=MAP["miss"], label="hidden surface, missed", **sq),
                        Line2D([], [], color=MAP["fa"], label="empty space predicted as surface", **sq),
                        Line2D([], [], marker="^", ls="", color=C["ink"], ms=3.5, label="given camera")],
               loc="lower left", bbox_to_anchor=(gx - 0.005, -0.025), ncol=5, frameon=False, handletextpad=0.1,
               columnspacing=0.9, fontsize=6.4)
    save(fig, "fig_teaser")


# ------------------------------------------------------------------ claim 1
def fig_claim1():
    R = json.loads((FE / "frames_curve.json").read_text())
    S = json.loads((ROOT / "results" / "paper" / "stats.json").read_text())
    fig, ax = plt.subplots(1, 4, figsize=(6.875, 1.85), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.30, top=0.88, wspace=0.32)
    ctrl = curve(R, "control", "f1")
    for a, b in zip(ax[:3], ("vggt", "cut3r", "point3r")):
        col = C[b]
        a.plot(KS, ctrl[:, 0], color=C["control"], lw=0.9, zorder=1)
        for m, ls, lw in ((f"{b}_own", ":", 1.0), (f"{b}_true", "--", 1.0), (f"mix_{b}", "-", 1.7)):
            ks = [k for k in KS if m in R[next(iter(R))][str(k)]]
            v = curve(R, m, "f1", ks)
            a.fill_between(ks, v[:, 1], v[:, 2], color=col, alpha=0.12, lw=0)
            a.plot(ks, v[:, 0], color=col, ls=ls, lw=lw, marker="o", ms=1.8)
        logx(a); a.set_ylim(0, 0.62); a.set_xlabel("frames given $k$")
        a.set_title(NAMES[b], color=col, weight="bold", pad=2)
        g = S["claim1"][b]["f1"]
        a.annotate("", (10, curve(R, f"mix_{b}", "f1", (10,))[0, 0]), (10, curve(R, f"{b}_true", "f1", (10,))[0, 0]),
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9))
        a.text(7.6, 0.36, f"+{g['mean']:.2f}", ha="right", color=col, fontsize=7, weight="bold")
    ax[0].set_ylabel("F1 on surface no frame saw")
    # protocol B AUC
    a = ax[3]
    for b in ("vggt", "cut3r", "point3r"):
        for m, ls, lw in ((f"{b}_f", ":", 1.0), (f"{b}_ft", "--", 1.0), (f"mix_{b}", "-", 1.7)):
            v = np.array([S["B"]["test"][str(k)][m][:2] for k in (5, 10, 20)])
            a.plot((5, 10, 20), v[:, 0], color=C[b], ls=ls, lw=lw, marker="o", ms=1.8)
    v = np.array([S["B"]["test"][str(k)]["control"][:2] for k in (5, 10, 20)])
    a.plot((5, 10, 20), v[:, 0], color=C["control"], lw=0.9)
    a.axhline(0.5, color=C["soft"], lw=0.5, ls=(0, (1, 2)))
    a.text(13, 0.505, "chance", fontsize=6, color=C["soft"])
    logx(a, (5, 10, 20)); a.set_ylim(0.45, 0.8); a.set_xlabel("random frames given $k$")
    a.set_title("held-out views: AUC", color=C["ink"], weight="bold", pad=2)
    fig.legend(handles=[Line2D([], [], color=C["ink"], ls=":", lw=1.0, label="conventional pipeline, own cameras"),
                        Line2D([], [], color=C["ink"], ls="--", lw=1.0, label="conventional pipeline, true cameras"),
                        Line2D([], [], color=C["ink"], ls="-", lw=1.7, label="same architecture, our pipeline"),
                        Line2D([], [], color=C["control"], lw=0.9, label="position-only control")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.015), handlelength=2.2)
    save(fig, "fig_claim1")


# ------------------------------------------------------------------ claim 2
def fig_claim2():
    R = json.loads((FE / "frames_curve.json").read_text())
    AB = json.loads((FE / "ablation_curve.json").read_text())
    B = json.loads((FE / "bench_mixers.json").read_text())
    mixers = (("mix_vggt", "dinov2_mix_vggt", "VGGT mixer (global)", C["vggt"]),
              ("mix_cut3r", "dinov2_mix_cut3r", "CUT3R mixer (state)", C["cut3r"]),
              ("mix_point3r", "dinov2_mix_point3r", "Point3R mixer (pointers)", C["point3r"]),
              ("ours", "dinov2_depth_fuse", "Ours: geometry-prior attention", C["ours"]))
    fig, ax = plt.subplots(1, 4, figsize=(6.875, 1.85))
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.30, top=0.88, wspace=0.42)
    for a, (met, title, lim) in zip(ax[:2], (("f1", "(a) unseen-surface F1", (0.46, 0.59)),
                                             ("fill", "(b) hidden surface recovered", (0.5, 0.75)))):
        for key, _, lab, col in mixers:
            v = curve(R, key, met)
            a.plot(KS, v[:, 0], color=col, lw=1.8 if key == "ours" else 1.0, marker="o", ms=2 if key == "ours" else 1.5,
                   zorder=3 if key == "ours" else 2)
        logx(a); a.set_ylim(*lim); a.set_xlabel("frames given $k$"); a.set_title(title, loc="left", pad=2)
    a = ax[2]
    for _, run, lab, col in mixers:
        v = np.array([boot([AB[run][r][str(k)]["auc"] for r in AB[run]]) for k in KS])
        a.plot(KS, v[:, 0], color=col, lw=1.8 if run == "dinov2_depth_fuse" else 1.0, marker="o", ms=1.8)
    logx(a); a.set_ylim(0.66, 0.715); a.set_xlabel("frames given $k$"); a.set_title("(c) AUC, threshold-free", loc="left", pad=2)
    a = ax[3]
    kb = [int(k) for k in B["ks"]]
    for key, _, lab, col in mixers:
        a.plot(kb, [B[key][str(k)]["mix_ms"] for k in kb], color=col, lw=1.8 if key == "ours" else 1.0, marker="o",
               ms=1.8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(kb, [str(k) for k in kb]); a.minorticks_off()
    a.set_xlim(4.3, 112); a.grid(axis="y", color=C["grid"], lw=0.6)
    a.set_xlabel("frames given $k$"); a.set_ylabel("mixer time (ms)", labelpad=1)
    a.set_title("(d) cost", loc="left", pad=2)
    fig.legend(handles=[Line2D([], [], color=col, lw=1.8 if key == "ours" else 1.0, label=lab)
                        for key, _, lab, col in mixers],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.015))
    save(fig, "fig_claim2")


# ------------------------------------------------------------------ ablation
def fig_ablation():
    AB = json.loads((FE / "ablation_curve.json").read_text())
    rows = (("dinov2", "(a) frozen DINOv2", "#adb5bd"),
            ("dinov2_depth_distill", "(b) streaming geometry prior", "#c9a227"),
            ("dinov2_vggtmini", "(c) VGGT-style, BYOL-100 + KL", "#6c8ebf"),
            ("dinov2_geostream", "(d) two-stream, BYOL-100 + KL", "#7048e8"),
            ("dinov2_depth_ae", "(e) (d) with depth-AE distillation", "#2f9e44"),
            ("dinov2_depth_fuse", "(f) ours (full)", C["ours"]))
    fig, ax = plt.subplots(1, 2, figsize=(3.3, 1.75))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.42, top=0.9, wspace=0.42)
    for a, (met, title) in zip(ax, (("f1", "unseen-surface F1"), ("auc", "AUC (threshold-free)"))):
        for run, lab, col in rows:
            v = np.array([boot([AB[run][r][str(k)][met] for r in AB[run]]) for k in KS])
            a.plot(KS, v[:, 0], color=col, lw=1.7 if run == "dinov2_depth_fuse" else 0.9, marker="o", ms=1.6)
        logx(a); a.set_xlabel("frames given $k$"); a.set_title(title, pad=2)
    fig.legend(handles=[Line2D([], [], color=col, lw=1.7 if r == "dinov2_depth_fuse" else 0.9, label=lab)
                        for r, lab, col in rows], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=6.0, columnspacing=0.8, handlelength=1.6)
    save(fig, "fig_ablation")


# ------------------------------------------------------------------ byol teacher panel
def fig_byol():
    import depth_arch_figure as daf
    b = dict(np.load(daf.BYOL_CACHE, allow_pickle=True))
    plt.rcParams.update({"font.family": "Segoe UI", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(18.5, 3.6))
    daf.byol_panel(fig, b)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_byol.pdf"); fig.savefig(OUT / "fig_byol.png", dpi=150)
    plt.close(fig)
    style()
    print("wrote", OUT / "fig_byol.pdf")


if __name__ == "__main__":
    style()
    names = sys.argv[1:] or ["teaser", "claim1", "claim2", "ablation", "byol"]
    for n in names:
        globals()[f"fig_{n}"]()
