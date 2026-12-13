#!/usr/bin/env python3
"""The three k* in one figure: geometric (what the views see), representational (frozen model), amortized
(trained model). Reads results/performance/<run>/metrics.csv, no recompute.

  geometric k*        O(k), oracle counting: share of the room the k views actually see (exact)
  representational k* frozen representation + probe (default: dinov2)
  amortized k*        trained representation + probe (default: dinov2_geostream)
  k* = first k where the curve reaches 95% of its OWN value at k = 100.

Two rows: objects (objects found) and voxels (average precision). Two columns:
  saturation  each curve / its value at k = 100, k* marked     (how fast it stops gaining)
  level       absolute score                                    (what that k* is worth)

  python eval/kstar.py
  python eval/kstar.py --frozen dinov2 --trained dinov2_geostream
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.compare import label_of, load_rows  # noqa: E402
from eval.evaluate import OUT, curves, k_first  # noqa: E402
from utils.plotting import smooth  # noqa: E402

ROWS = [("obj_found", "Objects found (>= 70% of surface)"), ("iou", "Voxels: IoU")]
COLORS = {"geo": "#3d3d3a", "rep": "#2a78d6", "amo": "#eb6834", "sota": "#e34948"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frozen", default="dinov2")
    p.add_argument("--trained", default="dinov2_geostream")
    p.add_argument("--sota", default="sota_vggt", help="state-of-the-art run (added if its metrics exist)")
    p.add_argument("--smooth", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT / "kstar.png")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#3d3d3a",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    frozen, trained = load_rows(args.frozen), load_rows(args.trained)
    n_test = len({r["video_id"] for r in frozen})
    series = [("geo", "Geometric: what the k views see, O(k)", frozen, "O", True),
              ("rep", f"Representational: {label_of(args.frozen)} (frozen)", frozen, "R", False),
              ("amo", f"Amortized: {label_of(args.trained)} (trained)", trained, "R", False)]
    if (OUT / args.sota / "metrics.csv").exists():
        series.append(("sota", "State of the art: VGGT (RGB only, CVPR 2025)", load_rows(args.sota), "R", True))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    table = {}
    for row, (m, title) in enumerate(ROWS):
        ax_s, ax_l = axes[row]
        for key, label, rows, s, exact in series:
            ks, y, se = curves(rows, f"{s}_{m}")
            c = y if exact else smooth(y, args.smooth)
            rel = c / c[-1]
            k95 = k_first(ks, rel, 0.95)
            col = COLORS[key]
            ax_s.plot(ks, rel, color=col, lw=2.2, label=f"{label.split(':')[0]} k* = {k95}")
            if k95 is not None:
                ax_s.axvline(k95, color=col, lw=1, ls=":")
            if not exact:
                ax_l.fill_between(ks, smooth(y - se, args.smooth), smooth(y + se, args.smooth), color=col, alpha=0.12, lw=0)
            ax_l.plot(ks, c, color=col, lw=2.2, label=label)
            if k95 is not None:
                ax_l.plot([k95], [c[ks == k95][0]], "o", color=col, ms=8, mec="white", mew=2)
            table.setdefault(m, {})[key] = {"k_star": k95, "value_at_k_star": round(float(c[ks == k95][0]), 4) if k95 else None,
                                            "value_at_100": round(float(c[-1]), 4),
                                            **{f"k{k}": round(float(c[ks == k][0]), 4) for k in (1, 5, 10, 20, 50) if k in ks}}
        ax_s.axhline(0.95, color="#8a8984", lw=1, ls="--")
        ax_s.set_title(f"{title}: saturation (value / value at k = 100)", fontsize=12, loc="left")
        ax_l.set_title(f"{title}: level (dot = value at its k*)", fontsize=12, loc="left")
        ax_s.legend(loc="lower right", frameon=False, fontsize=10, title="k* = first k reaching 95%", title_fontsize=9)
        for ax in (ax_s, ax_l):
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.02, 1.05)
            ax.set_xlabel("views k (first k frames of the greedy pool)")
            ax.grid(axis="y", color="#e4e3dc", lw=0.8)
    h, lab = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.04, 0.95), ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"Geometric vs. representational vs. amortized k*, {n_test} held-out ARKitScenes rooms",
                 fontsize=14, x=0.04, ha="left")
    fig.text(0.04, 0.01, f"Model curves: moving average over {args.smooth} k-values, band = +/-1 SE over rooms. "
             "Geometric curve: exact counting of what the views saw. Same probe recipe for both models.",
             fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    for m, t in table.items():
        print(f"\n{m}")
        for key, v in t.items():
            print(f"  {key}: k* = {v['k_star']}, value at k* = {v['value_at_k_star']}, at k=100 = {v['value_at_100']}, "
                  f"k10 = {v.get('k10')}")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
