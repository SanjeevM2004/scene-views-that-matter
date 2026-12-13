#!/usr/bin/env python3
"""Overlay several evaluated models on one figure (reads results/performance/<run>/metrics.csv, no recompute).

Curves (references from the first run): oracle representation + same probe G(k), oracle counting O(k),
position-only control B(k); then R(k) of each run. Panels and smoothing exactly as in eval/evaluate.py,
including the saturation panel (each curve divided by its own value at k = 100).

  python eval/compare.py dinov2 dinov2_attn dinov2_proj dinov2_proj_attn
  python eval/compare.py dinov2 dinov2_proj --out results/performance/my_comparison.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `models`/`utils` imports work
from eval.evaluate import METRICS, OUT, PANELS, curves, k_first, sparse_mask  # noqa: E402
from models import get_model  # noqa: E402
from utils.plotting import smooth  # noqa: E402

MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORACLE, CONTROL = "#3d3d3a", "#8a8984"


def load_rows(run: str) -> list[dict]:
    with open(OUT / run / "metrics.csv") as fh:
        return [{k: (v if k == "video_id" else float(v) if v not in ("", "nan") else np.nan)
                 for k, v in r.items()} for r in csv.DictReader(fh)]


def label_of(run: str) -> str:
    try:
        return get_model(run).label
    except KeyError:
        return run


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders under results/performance/")
    p.add_argument("--smooth", type=int, default=7)
    p.add_argument("--out", type=Path, default=None, help="default: comparison.png (comparison_key.png with --key)")
    p.add_argument("--key", action="store_true",
                   help="key plots only: objects found (all / visible / hidden) and object AUC, 2 x 2")
    args = p.parse_args()
    args.out = args.out or OUT / ("comparison_key.png" if args.key else "comparison.png")
    panels = ["obj_found", "obj_visible", "obj_hidden", "obj_auc"] if args.key else PANELS

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#3d3d3a",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})

    data = {r: load_rows(r) for r in args.runs}
    first = data[args.runs[0]]
    n_test = len({r["video_id"] for r in first})
    w = args.smooth
    refs = [("O", "Geometry: what the k views see", ORACLE, "-", True),
            ("B", "Position-only control", CONTROL, "--", False)]
    refs = [r for r in refs if f"{r[0]}_iou" in first[0]]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5)) if args.key else plt.subplots(3, 3, figsize=(19, 15))
    titles = dict(METRICS)
    table = {}

    def draw(ax, ks, y, se, col, ls, exact, label):
        if exact:
            ax.plot(ks, y, color=col, lw=1.8, ls=ls, label=label)
            return
        if se is not None:
            ax.fill_between(ks, smooth(y - se, w), smooth(y + se, w), color=col, alpha=0.12, lw=0)
        ax.plot(ks, smooth(y, w), color=col, lw=2, ls=ls, label=label)

    for ax, m in zip(axes.flat, panels):
        if m == "saturation":
            continue
        title = titles[m]
        for key, label, col, ls, exact in refs:
            ks, y, se = curves(first, f"{key}_{m}")
            if m == "obj_hidden":
                y = np.where(sparse_mask(first, f"{key}_{m}"), np.nan, y)
            draw(ax, ks, y, None, col, ls, exact, label)
        for i, (run, rows) in enumerate(data.items()):
            ks, r, se = curves(rows, f"R_{m}")
            if m == "obj_hidden":
                bad = sparse_mask(rows, f"R_{m}")
                r, se = np.where(bad, np.nan, r), np.where(bad, np.nan, se)
            draw(ax, ks, r, se, MODEL_COLORS[i], "-", False, label_of(run))
            table.setdefault(run, {})[m] = {int(k): round(float(r[ks == k][0]), 4)
                                            for k in (1, 5, 10, 20, 50, 100) if k in ks}
        ax.set_title(title, fontsize=12, loc="left", color="#0b0b0b")
    if "saturation" in panels:
        ax = axes.flat[panels.index("saturation")]
        lines = [(k, lab, c, ls, ex, first) for k, lab, c, ls, ex in refs if k != "B"] + \
                [("R", label_of(run), MODEL_COLORS[i], "-", False, rows) for i, (run, rows) in enumerate(data.items())]
        for key, label, col, ls, exact, rows in lines:
            ks, y, _ = curves(rows, f"{key}_iou")
            c = y if exact else smooth(y, w)
            rel = c / c[-1]
            ax.plot(ks, rel, color=col, lw=2, ls=ls, label=f"{label}: k* = {k_first(ks, rel, 0.95)}")
        ax.axhline(0.95, color=CONTROL, lw=1, ls=":")
        ax.set_title("Saturation: IoU / its own value at k = 100", fontsize=12, loc="left", color="#0b0b0b")
        ax.legend(loc="lower right", frameon=False, fontsize=9, title="k* = first k reaching 95%", title_fontsize=9)
    for ax in axes.flat:
        ax.set_xlim(0, max(r["k"] for r in first))
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("views k (first k frames of the greedy pool)")
        ax.grid(axis="y", color="#e4e3dc", lw=0.8)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.04, 0.955 if args.key else 0.967),
               ncol=3 if args.key else 6, frameon=False, fontsize=10)
    fig.suptitle(f"How many views? {'objects in the scene' if args.key else 'model comparison'}, "
                 f"{n_test} held-out ARKitScenes rooms",
                 fontsize=14, x=0.04, ha="left", color="#0b0b0b")
    fig.text(0.04, 0.01, f"Probe curves: moving average over {w} k-values, band = +/-1 SE over rooms. "
             "Every probe curve (oracle representation, control, models) uses the same probe and threshold. "
             "Oracle counting is exact. Hidden objects: shown while >= 10 rooms still have some.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 0.9 if args.key else 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    ks_rep = (1, 5, 10, 20, 50, 100)
    for m in [m for m in ("ap", "info", "obj_found", "obj_auc") if m in panels and f"G_{m}" in first[0]]:     # share of the oracle's advantage over the control recovered by each model
        _, g, _ = curves(first, f"G_{m}")
        ks0, b, _ = curves(first, f"B_{m}")
        print(f"\ngap closed ({m}) = (R - B) / (G - B): " + "  ".join(f"k={k}" for k in ks_rep))
        for run, rows in data.items():
            ks, r, _ = curves(rows, f"R_{m}")
            vals = [(r[ks == k][0] - b[ks0 == k][0]) / max(g[ks0 == k][0] - b[ks0 == k][0], 1e-6)
                    if k in ks else np.nan for k in ks_rep]
            table[run][f"gap_closed_{m}"] = {k: round(float(v), 4) for k, v in zip(ks_rep, vals)}
            print(f"  {run:18s} " + "  ".join(f"{v:.3f}" for v in vals))
    for m in [m for m in ("iou", "ap", "unseen", "obj_found", "obj_visible", "obj_hidden", "obj_auc") if m in panels]:
        print(f"\n{m}: " + "  ".join(f"k={k}" for k in (1, 5, 10, 20, 50, 100)))
        for run in args.runs:
            print(f"  {run:18s} " + "  ".join(f"{table[run][m].get(k, np.nan):.3f}" for k in (1, 5, 10, 20, 50, 100)))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
