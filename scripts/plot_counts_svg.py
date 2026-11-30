"""Counting results vs number of views as a static SVG (Python standard library only).

  python scripts/plot_counts_svg.py figures/counting_vs_views.json figures/counting_vs_views.svg

Two panels (one measure each, no dual axis): count error (lower is better) and exact-count
accuracy (higher is better) vs K on a log2 axis. Mean +- 1 sd over seeds. Colours are the first
four slots of the dataviz reference categorical palette, in fixed order; line dashes and direct
labels carry identity too, so colour is never the only cue.
"""
import json
import math
import sys

SERIES = [  # key, label, colour, dash, width
    ("student", "Exp1 encoder z (frozen, no count labels)", "#2a78d6", "", 2.5),
    ("raw", "Raw DINOv2 CLS", "#eb6834", "", 2),
    ("raw+pose", "Raw DINOv2 + learned pose code", "#1baf7a", "6 4", 2),
    ("supervised", "Same encoder trained on counts (reference)", "#eda100", "2 3", 2),
]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def panel(out, data, ks, metric, x0, y0, w, h, lo, hi, step, title, better, labels):
    X = lambda k: x0 + (math.log2(k) - 1) / (math.log2(ks[-1]) - 1) * w        # noqa: E731
    Y = lambda v: y0 + h - (v - lo) / (hi - lo) * h                              # noqa: E731
    out.append(f'<text x="{x0}" y="{y0 - 14}" font-size="14" font-weight="600" fill="{INK}">{esc(title)}</text>')
    out.append(f'<text x="{x0 + w}" y="{y0 - 14}" font-size="12" text-anchor="end" fill="{INK2}">{esc(better)}</text>')
    v = lo
    while v <= hi + 1e-9:
        y = Y(v)
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{INK2}">{v:.2f}</text>')
        v += step
    for k in ks:
        out.append(f'<text x="{X(k):.1f}" y="{y0 + h + 18}" font-size="11" text-anchor="middle" fill="{INK2}">{k}</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 38}" font-size="12" text-anchor="middle" fill="{INK2}">'
               f'context views K (log scale)</text>')
    for key, label, col, dash, lw in SERIES:
        pts = data[key][metric]
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(k):.1f},{Y(m):.1f}" for i, (k, (m, _)) in enumerate(zip(ks, pts)))
        out.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="{lw}" stroke-dasharray="{dash}" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for k, (m, sd) in zip(ks, pts):
            x = X(k)
            if sd > 0:
                out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y(m - sd):.1f}" y2="{Y(m + sd):.1f}" stroke="{col}" stroke-width="1.2"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{Y(m):.1f}" r="4" fill="{col}" stroke="{SURF}" stroke-width="2">'
                       f'<title>{esc(label)}, K={k}: {m:.3f} ± {sd:.3f}</title></circle>')
        if labels:
            m = pts[-1][0]
            out.append(f'<text x="{X(ks[-1]) + 10:.1f}" y="{Y(m) + 4 + labels.get(key, 0):.1f}" font-size="11" fill="{INK}">'
                       f'{esc(label.split(" (")[0])}</text>')
    return X, Y


def main(src, dst):
    d = json.load(open(src))
    ks, rows = d["ks"], d["rows"]
    W, H = 1180, 520
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {W} {H}" '
           f'font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
           f'<text x="40" y="34" font-size="18" font-weight="600" fill="{INK}">Counting objects from K views: the view-prediction '
           f'encoder matches raw DINOv2 with about twice the views</text>',
           f'<text x="40" y="56" font-size="12" fill="{INK2}">Per-class instance counts, 17 classes, ARKitScenes Validation fold '
           f'(549 scans). Same attentive probe and test view subsets for every row. Mean ± 1 s.d. over 3 seeds.</text>']
    lx = 40
    for key, label, col, dash, lw in SERIES:                                     # legend, one row
        out.append(f'<line x1="{lx}" x2="{lx + 26}" y1="84" y2="84" stroke="{col}" stroke-width="{lw}" stroke-dasharray="{dash}"/>')
        out.append(f'<circle cx="{lx + 13}" cy="84" r="4" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        out.append(f'<text x="{lx + 32}" y="88" font-size="12" fill="{INK}">{esc(label)}</text>')
        lx += 34 + 7.0 * len(label) + 18
    X, Y = panel(out, rows, ks, "mae_present", 80, 130, 400, 300, 0.72, 0.92, 0.04,
                 "Count error on present classes (MAE)", "lower is better",
                 {"raw": -3, "raw+pose": 3, "student": 0, "supervised": 0})
    # the "half the views" reading, drawn only where the data support it: K=4 encoder vs K=8 raw
    ys, yr = Y(rows["student"]["mae_present"][1][0]), Y(rows["raw"]["mae_present"][2][0])
    out.append(f'<line x1="{X(4):.1f}" x2="{X(8):.1f}" y1="{ys:.1f}" y2="{ys:.1f}" stroke="{INK2}" stroke-width="1" stroke-dasharray="3 3"/>')
    tx, ty = X(2) + 6, Y(0.752)                                                  # empty lower-left corner
    out.append(f'<line x1="{(X(4) + X(8)) / 2:.1f}" y1="{ys:.1f}" x2="{tx + 120:.1f}" y2="{ty - 16:.1f}" '
               f'stroke="{INK2}" stroke-width="1"/>')
    out.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="11" fill="{INK}">Encoder with 4 views (0.818)</text>')
    out.append(f'<text x="{tx:.1f}" y="{ty + 15:.1f}" font-size="11" fill="{INK}">≈ raw with 8 views (0.815)</text>')
    panel(out, rows, ks, "acc_present", 720, 130, 400, 300, 0.38, 0.50, 0.02,
          "Exact count correct on present classes", "higher is better", None)
    out.append(f'<text x="40" y="{H - 30}" font-size="11" fill="{INK2}">Y-axes are zoomed. No-view baseline (always predict the '
               f'training mean): MAE 1.18, exact 0.19, off-scale.</text>')
    out.append(f'<text x="40" y="{H - 14}" font-size="11" fill="{INK2}">The encoder was trained with K ≤ 8, so K=16 is out of '
               f'distribution. Error bars: ±1 s.d. over seeds.</text>')
    out.append("</svg>")
    open(dst, "w", encoding="utf-8").write("\n".join(out))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
