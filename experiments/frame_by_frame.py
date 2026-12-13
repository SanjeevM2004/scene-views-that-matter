"""Frame by frame: what each method gets right about the room as cameras are added.

Rows    : what the cameras saw (geometry only) | VGGT-1B | VGGT-style trained on our rooms | control | ours
Columns : 1, 2, 3, 5, 10, 20 given frames (the first k of the pool; same cameras in every row; newest camera in red)
Cell    : the room seen from above (floor and ceiling removed), every labelled voxel at its real position:
          dark teal  = surface a camera saw, predicted as surface
          green      = surface NO camera saw, predicted as surface (completion)
          orange     = surface predicted as empty (missed)
          magenta x  = empty space predicted as surface (noise)
Thresholds: each probe's own validation-tuned threshold; VGGT-1B is binary (needs >= 2 frames).
Bottom  : surface covered and share of predicted surface that is real, vs. frames.

  python experiments/frame_by_frame.py --rooms 48018381,47333937
"""
from __future__ import annotations

import argparse
import gc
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

from utils.room import Room  # noqa: E402
from utils.scene_viz import predict  # noqa: E402
from topdown import plan_axes, world_up  # noqa: E402
from what_we_can_do import COL, PACKS, load_models, vggt_pred  # noqa: E402

OUT = Path(__file__).resolve().parent / "plots" / "main"
KS = (1, 2, 3, 5, 10, 20)
C_SEEN, C_COMP, C_MISS, C_FA, C_EMPTY = "#0b6e69", "#38d430", "#ff9f1c", "#ff2bd6", "#ececec"
ROWS = (("cams", "What the cameras saw\n(geometry only, no learning)", "#1f3b73"),
        ("vggt", "VGGT-1B\n(state of the art, zero-shot)", COL["vggt"]),
        ("trained", "VGGT-style,\ntrained on our rooms", COL["trained"]),
        ("control", "Control:\ncamera layout only", "#555555"),
        ("ours", "Ours", COL["ours"]))


def cams(a, rm, S, P2, up, scale):
    for j, f in enumerate(S):
        c = P2(rm.C[f].cpu().numpy()[None])[0]
        fwd = rm.R[f].cpu().numpy()[:, 2]
        fwd = fwd - (fwd @ up) * up
        g = P2(rm.C[f].cpu().numpy()[None] + fwd[None] / max(np.linalg.norm(fwd), 1e-6) * scale)[0] - c
        side = np.array([-g[1], g[0]]) * 0.55
        new = j == len(S) - 1
        a.fill([c[0], c[0] + g[0] + side[0], c[0] + g[0] - side[0]], [c[1], c[1] + g[1] + side[1], c[1] + g[1] - side[1]],
               color="#e0002a" if new else "#1f3b73", alpha=0.55 if new else 0.3, lw=0, zorder=5)
        a.plot(*c, "o", color="#e0002a" if new else "#1f3b73", ms=5, zorder=6)


@torch.no_grad()
def room_figure(vid, models, probes):
    rm = Room(PACKS / vid, "cuda", models["ours"].token_cache)
    occ, free = rm.occ, rm.free
    n_occ = len(occ)
    up = world_up(rm)
    a1, a2 = plan_axes(up)
    P2 = lambda X: np.stack([X @ a1, X @ a2], 1)
    floor = np.percentile(occ @ up, 1)
    band = lambda X: ((X @ up) > floor + 0.10) & ((X @ up) < floor + 2.0)
    bo, bf = band(occ), band(free)
    xo, xf = P2(occ[bo]), P2(free[bf])
    lo, hi = xo.min(0) - 0.3, xo.max(0) + 0.3
    vox = float(np.load(rm.pack / "pack.npz")["voxel"])
    ij_o, ij_f = np.floor(xo / vox).astype(int), np.floor(xf / vox).astype(int)
    cells, inv = np.unique(np.r_[ij_o, ij_f], axis=0, return_inverse=True)
    inv = inv.ravel()
    cell_o, cell_f = inv[:len(ij_o)], inv[len(ij_o):]
    centres = (cells + 0.5) * vox

    def draw_cells(a, cell_o, cell_f, po, pf, sb):
        """One colour per floor cell (10 cm column, floor to 2 m): a cell with true surface is coloured by whether
        most of that surface is predicted (dark teal if a camera saw most of it, green if not, orange if missed);
        a cell with no surface is magenta if most of its empty space is predicted as surface, else light grey."""
        n = len(cells)
        ns = np.bincount(cell_o, minlength=n)
        nsp = np.bincount(cell_o, weights=po, minlength=n)
        nss = np.bincount(cell_o, weights=sb, minlength=n)
        nf = np.bincount(cell_f, minlength=n)
        nfp = np.bincount(cell_f, weights=pf, minlength=n)
        has = ns > 0
        hit = has & (nsp >= 0.5 * ns)
        cat = {C_SEEN: hit & (nss >= 0.5 * ns), C_COMP: hit & (nss < 0.5 * ns), C_MISS: has & ~hit,
               C_FA: ~has & (nf > 0) & (nfp >= 0.5 * np.maximum(nf, 1)), C_EMPTY: ~has & (nf > 0) & (nfp < 0.5 * nf)}
        for col_, msk in cat.items():
            a.scatter(centres[msk, 0], centres[msk, 1], s=9, c=col_, marker="s", lw=0)
    scale = 0.07 * max(hi - lo)
    stats = {r[0]: {"cov": [], "comp": [], "prec": []} for r in ROWS}
    fig = plt.figure(figsize=(5.2 * len(KS) + 3.2, 5.0 * len(ROWS) + 6.5))
    gs = fig.add_gridspec(len(ROWS) + 1, len(KS) + 1, width_ratios=[0.55] + [1] * len(KS),
                          height_ratios=[1] * len(ROWS) + [1.15], hspace=0.28, wspace=0.05, top=0.95, bottom=0.13)
    for r, (key, label, colr) in enumerate(ROWS):
        a = fig.add_subplot(gs[r, 0])
        a.axis("off")
        a.text(0.95, 0.5, label, ha="right", va="center", fontsize=18, weight="bold", color=colr)
    for c, k in enumerate(KS):
        S = np.arange(k)
        cs, _ = rm.observed_counts(S)
        seen = cs > 0
        preds = {"cams": np.r_[seen, np.zeros(len(free), bool)]}
        for m, mod, pr in (("ours", models["ours"], probes["R"]), ("trained", models["trained"], probes["T"]),
                           ("control", None, probes["B"])):
            res = predict(rm, mod, pr, S)
            preds[m] = res["P"]
            del res
        preds["vggt"] = vggt_pred(rm, k)[0] if k >= 2 else None
        for r, (key, label, colr) in enumerate(ROWS):
            a = fig.add_subplot(gs[r, c + 1])
            a.set_aspect("equal"); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color("#bbbbbb")
            if r == 0:
                a.set_title(f"{k} frame{'s' if k > 1 else ''} given", fontsize=19, weight="bold", pad=34)
            P = preds[key]
            if P is None:
                a.text(0.5, 0.5, "needs at least\n2 frames", transform=a.transAxes, ha="center", va="center",
                       fontsize=15, color="#777777")
                for v in stats[key].values():
                    v.append(np.nan)
                continue
            po, pf = P[:n_occ][bo], P[n_occ:][bf]
            sb = seen[bo]
            draw_cells(a, cell_o, cell_f, po, pf, sb)
            cams(a, rm, S, P2, up, scale)
            cov = po.mean()
            comp = (po & ~sb).sum() / max((~sb).sum(), 1)
            prec = po.sum() / max(po.sum() + pf.sum(), 1)
            stats[key]["cov"].append(cov); stats[key]["comp"].append(comp); stats[key]["prec"].append(prec)
            a.set_title(f"surface covered {cov:.0%}  (unseen part {comp:.0%})\n{prec:.0%} of predicted surface is real",
                        fontsize=12.5, color=colr)
    # bottom row: curves + legend
    a = fig.add_subplot(gs[-1, 1:3])
    for key, label, colr in ROWS:
        a.plot(KS, stats[key]["cov"], "o-", color=colr, lw=3, ms=7, label=label.replace("\n", " "))
    a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.set_ylim(0, 1)
    a.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    a.set_xlabel("frames given"); a.set_title("Surface covered (all room surface)", fontsize=16)
    a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[-1, 3:5])
    for key, label, colr in ROWS[1:]:
        a.plot(KS, stats[key]["comp"], "o-", color=colr, lw=3, ms=7)
    a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.set_ylim(0, 1)
    a.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    a.set_xlabel("frames given"); a.set_title("Unseen surface filled in (completion)", fontsize=16)
    a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[-1, 5:7])
    for key, label, colr in ROWS[1:]:
        a.plot(KS, stats[key]["prec"], "o-", color=colr, lw=3, ms=7)
    a.set_xscale("log"); a.set_xticks(KS, [str(k) for k in KS]); a.set_ylim(0, 1)
    a.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    a.set_xlabel("frames given"); a.set_title("Predicted surface that is real (precision)", fontsize=16)
    a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    sq = dict(marker="s", ls="", ms=14)
    handles = [Line2D([], [], color=C_SEEN, label="surface a camera saw,\npredicted as surface", **sq),
               Line2D([], [], color=C_COMP, label="surface NO camera saw,\npredicted as surface (completion)", **sq),
               Line2D([], [], color=C_MISS, label="surface predicted as\nempty (missed)", **sq),
               Line2D([], [], color=C_FA, label="empty space predicted\nas surface (noise)", **sq),
               Line2D([], [], color="#cfcfcf", label="empty space, correctly\nleft empty", **sq),
               Line2D([], [], marker="^", ls="", color="#1f3b73", alpha=0.5, ms=15, label="given camera\n(position, view)"),
               Line2D([], [], marker="^", ls="", color="#e0002a", alpha=0.7, ms=15, label="camera added in\nthis column")]
    leg1 = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=7, fontsize=14,
                      title="Map colours (each square = a 10 cm column of the room, floor to 2 m)", title_fontsize=16,
                      frameon=True)
    fig.add_artist(leg1)
    fig.legend(handles=[Line2D([], [], color=colr, lw=4, label=label.replace("\n", " ")) for _, label, colr in ROWS],
               loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=5, fontsize=14, title="Curves",
               title_fontsize=15, frameon=True)
    fig.suptitle(f"Room {vid} seen from above: what each method predicts as cameras are added "
                 "(floor and ceiling removed; same cameras in every row)", fontsize=23, weight="bold", y=0.975)
    fig.savefig(OUT / f"9_frame_by_frame_{vid}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    for key, *_ in ROWS:
        print(f"  {vid} {key:8s} cov " + " ".join("--" if np.isnan(v) else f"{v:.2f}" for v in stats[key]["cov"])
              + " | prec " + " ".join("--" if np.isnan(v) else f"{v:.2f}" for v in stats[key]["prec"]))
    del rm
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default="48018381,47333937")
    a = ap.parse_args()
    models, probes = load_models()
    for vid in a.rooms.split(","):
        room_figure(vid, models, probes)


if __name__ == "__main__":
    main()
