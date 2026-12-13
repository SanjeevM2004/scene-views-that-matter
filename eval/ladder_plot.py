#!/usr/bin/env python3
"""The target-ladder figures (one panel per ladder level) and the k* table, from saved metrics only.

  Figure A  pretrained / zero-shot:   geometric O(k) | frozen DINOv2 (representational baseline) | VGGT-1B
  Figure B  trained on our 200 rooms: geometric O(k) | frozen DINOv2 | VGGT-style (ours-data) | ours
Every curve is read from results/performance/<run>/metrics.csv (columns <S>_lad_<level>), so the figures
can be regenerated at any time without running a model.

k* per level and method, two definitions (both saved):
  relative  first k reaching 95% of the curve's own value at its largest k   (how fast it stops gaining)
  common    first k reaching a common level = 90% of the geometric curve's value at k = 100
            (how many views to know the room as well as 90% of what the full scan shows)

  python eval/ladder_plot.py
Outputs: results/performance/ladder/ladder_pretrained.png, ladder_trained.png, ladder_kstar.json
         (+ a copy of the trained figure in analysis/results/performance/)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.compare import load_rows  # noqa: E402
from eval.evaluate import OUT, curves, k_first  # noqa: E402
from eval.ladder import LEVELS as ALL_LEVELS  # noqa: E402

# Main panels: occupancy at 50 cm and 10 cm only, so object and semantic levels get equal weight.
# (L2 1 m and L4 20 cm stay in the k* table; L1 is not informative in known space, see eval/ladder.py.)
LEVELS = ["Obj", "rec_acc", "L3", "L5", "O5", "rec_ok"]          # the four questions, see docs/evaluation_pipeline.md
DETAIL_LEVELS = ["O2", "O3", "O4"]                                 # supplementary semantic detail
TABLE_LEVELS = [lv for lv in ALL_LEVELS if lv != "L1"]
from utils.paths import PROJECT_ROOT  # noqa: E402
from utils.plotting import smooth  # noqa: E402

TITLES = {"rec_acc": "2. Object recognition: class correct (top-1)",
          "rec_ok": "2b. Recognised: right class + centroid < 30 cm",
          "L1": "L1  Room size", "L2": "L2  Occupancy @ 1 m", "L3": "L3  Occupancy @ 50 cm",
          "L4": "L4  Occupancy @ 20 cm", "L5": "4. Dense occupancy (10 cm): fine detail",
          "Obj": "1. Object detection: objects found",
          "O2": "O2  Classes present", "O3": "O3  Counts per class", "O4": "O4  Where (50 cm cell)",
          "O5": "5. Semantic occupancy: which object is at each voxel"}
TITLES["L3"] = "3. Coarse occupancy (50 cm)"
YLAB = {"L2": "Youden J (TPR - FPR)", "L3": "Youden J", "L4": "Youden J", "L5": "Youden J",
        "Obj": "share of objects", "O2": "F1", "O3": "count ratio", "O4": "F1", "O5": "mean IoU",
        "rec_acc": "share of objects", "rec_ok": "share of objects"}
STYLE = {   # method key: (label, colour, line style, marker)
    "geo": ("Geometric: what the k views see", "#3d3d3a", "-", None),
    "dinov2": ("DINOv2, frozen (representational baseline)", "#2a78d6", "-", None),
    "vggt": ("VGGT-1B, pretrained (RGB only)", "#e34948", "-", "o"),
    "cut3r": ("CUT3R, pretrained (RGB only, streaming)", "#6250d6", "-", None),
    "vggt_sem": ("VGGT-1B geometry + DINOv2 semantic probe", "#e34948", "--", "o"),
    "vggtmini": ("VGGT-style, trained on our data", "#eda100", "-", None),
    "cut3rmini": ("CUT3R-style, trained on our data", "#6250d6", "-", None),
    "point3rmini": ("Point3R-style, trained on our data", "#d6456b", "-", None),
    "ours": ("Two-stream + depth KL (batch, earlier)", "#1baf7a", "--", None),
    "depthae": ("Depth-AE, summed streams (ablation)", "#1baf7a", ":", None),
    "depthfuse": ("Ours: image x depth-prior fusion + near-hidden training", "#0b6e4f", "-", None),
    # controlled SOTA baselines (models/mixers.py): our pipeline + data, only the cross-view mixer swapped
    "mix_vggt": ("VGGT mixer (global attn), same pipeline + data", "#eda100", "--", "s"),
    "mix_cut3r": ("CUT3R mixer (recurrent state), same pipeline + data", "#6250d6", "--", "^"),
    "mix_point3r": ("Point3R mixer (3D pointer memory), same pipeline + data", "#d6456b", "--", "v"),
    "mix_none": ("No cross-view mixer (control), same pipeline + data", "#8a8984", ":", None),
}
MIXERS = ("mix_vggt", "mix_cut3r", "mix_point3r", "mix_none")


def method_curve(rows, series, level, exact):
    key = f"{series}_{level}" if level.startswith("rec_") else f"{series}_lad_{level}"
    if key not in rows[0]:                                # run scored before this metric existed
        return None
    ks, y, se = curves(rows, key)
    ok = ~np.isnan(y)
    ks, y, se = ks[ok], y[ok], se[ok]
    if len(ks) == 0:
        return None
    if not exact and len(ks) > 7:
        y, se = smooth(y, 3), smooth(se, 3)
    return ks, y, se


def figure(methods: list[tuple[str, list, str, bool]], path: Path, title: str, n_test: int, levels=None, zoom=False):
    """zoom: y-axis fitted to the plotted curves (use without the geometric curve, so small gaps are visible)."""
    levels = levels or LEVELS
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#3d3d3a", "font.family": "DejaVu Sans",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    ncol = 3
    nrow = (len(levels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol + 1, figsize=(5.2 * (ncol + 1), 4.75 * nrow + 0.5), sharex=True,
                             gridspec_kw={"width_ratios": [1] * ncol + [0.75]}, squeeze=False)
    for a in axes[:, -1]:
        a.axis("off")
    panels = [a for row in axes for a in row[:-1]]
    for a in panels[len(levels):]:
        a.axis("off")
    for ax, lev in zip(panels, levels):
        lo, hi = 1.0, 0.0
        for key, rows, series, exact in methods:
            c = method_curve(rows, series, lev, exact)
            if c is None:
                continue
            ks, y, se = c
            label, col, ls, mk = STYLE[key]
            if key != "geo":
                ax.fill_between(ks, np.clip(y - se, 0, 1), np.clip(y + se, 0, 1), color=col, alpha=0.13, lw=0)
            ax.plot(ks, y, color=col, lw=2.2, ls=ls, marker=mk, ms=3.5, label=label)
            lo, hi = min(lo, float(np.nanmin(y - se))), max(hi, float(np.nanmax(y + se)))
        ax.set_title(TITLES[lev], loc="left", fontsize=11, color="#0b0b0b")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
        ax.set_xlim(1, 100)
        if zoom and hi > lo:
            pad = 0.05 * (hi - lo)
            ax.set_ylim(max(-0.02, lo - pad), min(1.03, hi + pad))
        else:
            ax.set_ylim(-0.02, 1.03)
        ax.grid(axis="y", color="#e4e3dc", lw=0.8)
        ax.set_ylabel(YLAB[lev], fontsize=9)
    for ax in panels[:len(levels)]:
        ax.set_xlabel("views k (log scale)")
        ax.tick_params(labelbottom=True)
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    axes[0][-1].legend(h, lab, loc="upper left", frameon=False, fontsize=10.5)
    fig.suptitle(f"{title}  ({n_test} held-out ARKitScenes rooms, disjoint physical spaces)", x=0.03, ha="left",
                 fontsize=14, color="#0b0b0b")
    fig.text(0.03, 0.008, "Bands: +/-1 SE over rooms. Known (observed) space only. Occupancy: Youden's J over cells "
             "(everything-occupied scores 0). Detection: >= 70% of an object's surface (20 cm cells) predicted, <= 50% "
             "of nearby free cells. Recognition: object probe on the representation at the object's voxels.\n"
             "Semantic levels need class predictions, which geometry-only models (VGGT) do not produce.",
             fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def kstar_table(methods, geo_rows) -> dict:
    out = {}
    for lev in TABLE_LEVELS:
        g = method_curve(geo_rows, "O", lev, True)
        target = 0.9 * g[1][-1] if g is not None else None
        out[lev] = {"common_target": None if target is None else round(float(target), 4)}
        for key, rows, series, exact in methods:
            c = method_curve(rows, series, lev, exact)
            if c is None:
                continue
            ks, y, _ = c
            out[lev][key] = {"k_star_relative": k_first(ks, y / y[-1], 0.95) if y[-1] > 0 else None,
                             "k_star_common": k_first(ks, y, target) if target is not None else None,
                             "max_k_evaluated": int(ks[-1]),
                             **{f"at_k{k}": round(float(y[ks == k][0]), 4) for k in (1, 5, 10, 20, 50, 100) if k in ks}}
    return out


def load_any(run: str, key: str) -> list[dict]:
    """metrics.csv if the run is finished, else the per-room cache (partial run; label says how many rooms)."""
    if (OUT / run / "metrics.csv").exists():
        return load_rows(run)
    rows = []
    for f in sorted((OUT / run / "rooms").glob("*.json")):
        rows += [{k: (np.nan if v is None else float(v) if isinstance(v, (int, float)) and k != "video_id" else v)
                  for k, v in x.items()}
                 for x in json.loads(f.read_text())]
    n = len({r["video_id"] for r in rows})
    label, col, ls, mk = STYLE[key]
    STYLE[key] = (f"{label} (partial: {n} rooms)", col, ls, mk)
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frozen", default="dinov2")
    p.add_argument("--ours", default="dinov2_geostream")
    p.add_argument("--vggtmini", default="dinov2_vggtmini")
    p.add_argument("--vggt", default="sota_vggt_w518")
    p.add_argument("--cut3r", default="sota_cut3r")
    p.add_argument("--depthae", default="dinov2_depth_ae")      # streaming model (dinov2_depth_distill) dropped
    p.add_argument("--depthfuse", default="dinov2_depth_fuse")
    args = p.parse_args()
    out = OUT / "ladder"
    frozen = load_rows(args.frozen)
    n_test = len({r["video_id"] for r in frozen})
    have = lambda run: (OUT / run / "metrics.csv").exists() or any((OUT / run / "rooms").glob("*.json"))
    pre = [("geo", frozen, "O", True), ("dinov2", frozen, "R", False)]
    if have(args.vggt + "_sem_dinov2"):          # same geometry as VGGT, classes from the shared reader
        pre.append(("vggt_sem", load_rows(args.vggt + "_sem_dinov2"), "R", True))
    elif have(args.vggt):
        pre.append(("vggt", load_rows(args.vggt), "R", True))
    if have(args.cut3r):
        pre.append(("cut3r", load_any(args.cut3r, "cut3r"), "R", False))
    tr = [("geo", frozen, "O", True), ("dinov2", frozen, "R", False)]
    if have(args.vggtmini):
        tr.append(("vggtmini", load_rows(args.vggtmini), "R", False))
    for key in ("cut3rmini", "point3rmini"):                        # as-published SOTA baselines, VGGT-style recipe
        if have("dinov2_" + key):
            tr.append((key, load_any("dinov2_" + key, key), "R", False))
    if have(args.ours):
        tr.append(("ours", load_rows(args.ours), "R", False))
    if have(args.depthae):
        tr.append(("depthae", load_any(args.depthae, "depthae"), "R", False))
    if have(args.depthfuse):
        tr.append(("depthfuse", load_any(args.depthfuse, "depthfuse"), "R", False))
    mixers = [(k, load_any("dinov2_" + k, k), "R", False) for k in MIXERS if have("dinov2_" + k)]
    if mixers and have(args.depthfuse):                                 # controlled comparison: only the mixer differs
        fair = [("depthfuse", load_any(args.depthfuse, "depthfuse"), "R", False)] + mixers
        figure(fair, out / "ladder_mixers.png", "Fair SOTA comparison: same pipeline, data and losses; only the "
               "cross-view mixer differs", n_test, zoom=True)
    allm = tr + [m for m in pre if m[0] not in ("geo", "dinov2")]     # one figure with every method
    figure(allm, out / "ladder_all.png", "Target ladder, all methods", n_test)
    nogeo = [m for m in allm if m[0] != "geo"]
    figure(nogeo, out / "ladder_all_nogeo.png", "Target ladder, all methods (no geometric curve, zoomed y-axis)",
           n_test, zoom=True)
    figure(allm, out / "ladder_semantic_detail.png", "Semantic detail, all methods", n_test, DETAIL_LEVELS)
    ours = [m for m in tr if m[0] == "depthfuse"] or [m for m in tr if m[0] == "depthae"] or [m for m in tr if m[0] == "ours"]
    vggt = [m for m in pre if m[0] in ("vggt", "vggt_sem")]
    if ours and vggt:                                                   # head-to-head
        figure(ours + vggt, out / "ladder_ours_vs_vggt.png", "Ours vs. VGGT-1B (pretrained)", n_test)
    figure(pre, out / "ladder_pretrained.png", "Target ladder, pretrained models (zero-shot)", n_test)
    figure(tr, out / "ladder_trained.png", "Target ladder, models trained on our 200 rooms", n_test)
    trz = [m for m in tr if m[0] != "geo"]
    figure(trz, out / "ladder_trained_nogeo.png", "Models trained on our 200 rooms (no geometric curve, zoomed)",
           n_test, zoom=True)
    table = {"all": kstar_table(allm, frozen), "pretrained": kstar_table(pre, frozen), "trained": kstar_table(tr, frozen),
             "runs": {"frozen": args.frozen, "ours": args.ours, "vggtmini": args.vggtmini, "vggt": args.vggt,
                      "cut3r": args.cut3r}}
    (out / "ladder_kstar.json").write_text(json.dumps(table, indent=1))
    dst = PROJECT_ROOT / "analysis" / "results" / "performance"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "ladder_trained.png", dst / "ladder_trained.png")
    shutil.copy(out / "ladder_trained.pdf", dst / "ladder_trained.pdf")
    shutil.copy(out / "ladder_all.png", dst / "ladder_all.png")
    shutil.copy(out / "ladder_all_nogeo.png", dst / "ladder_all_nogeo.png")
    for fam in ("all",):
        print(f"\n== {fam}: k* common (views to reach 90% of the full-scan geometric value) | relative")
        for lev in TABLE_LEVELS:
            row = table[fam][lev]
            print(f"  {lev:4s} target {row['common_target']}: " + "  ".join(
                f"{k}={v['k_star_common']}|{v['k_star_relative']}" for k, v in row.items() if isinstance(v, dict)))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
