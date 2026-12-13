"""3-slide presentation: The problem / Our approach / Results (16:9 PDF). Plots and architectures first, few words.

  1 Problem   task + initial pose study (team images in experiments/plots/main/:
              Pose_Cross_Attn_Architecture.png + _results.jpeg)
  2 Approach  final architecture (experiments/plots/main/depth_architecture_final_version.png)
  3 Results   Claim 1 and Claim 2 (paper vector figures report/figures/fig_claim{1,2}.pdf, made by
              experiments/paper_figures.py); numbers in the bullets from results/paper/stats.json

  python experiments/make_slides_par.py  ->  presentation_3slides_problem_approach_results_v5.pdf (project root)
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
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

import make_slides as M  # noqa: E402

OUT = ROOT / "presentation_3slides_problem_approach_results_v5.pdf"
MAIN = ROOT / "experiments" / "plots" / "main"
FIGS = ROOT / "report" / "figures"
W, H, INK, SOFT, C = M.W, M.H, M.INK, M.SOFT, M.C
TOP = 0.835          # images start right under the title (no subtitle)


def put(fig, img, x, y_top, w):
    """Image with its top-left corner at (x, y_top) and width w (figure fractions); returns its height."""
    img = np.asarray(img.convert("RGB"))
    h = w * (W / H) * img.shape[0] / img.shape[1]
    a = fig.add_axes([x, y_top - h, w, h])
    a.imshow(img, interpolation="lanczos")
    a.axis("off")
    return h


def width_for(img, h):
    return h / ((W / H) * img.size[1] / img.size[0])


def pdf_img(name, dpi=450):
    pix = pymupdf.open(FIGS / f"{name}.pdf")[0].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def bullets(fig, x, y, w, h, title, lines, color, fc, fs=11.5):
    M.card(fig, x, y, w, h, fc)
    fig.text(x + 0.012, y + h - 0.032, title, fontsize=13, weight="bold", color=color, va="center")
    fig.text(x + 0.012, y + h - 0.07, "\n".join("• " + t for t in lines), fontsize=fs, color=INK, va="top",
             linespacing=1.5)


def label(fig, x, y, text, color):
    fig.text(x, y, text, fontsize=11, weight="bold", color=color, va="bottom")


# ------------------------------------------------------------------ 1  the problem
def slide_problem(pdf):
    fig = M.slide("THE PROBLEM", "Predict the 3D space that no camera saw", "", 1, C["geo"])
    x0, wl = 0.03, 0.2
    bullets(fig, x0, 0.47, wl, 0.355, "Problem",
            ["k posed RGB frames →\n   occupancy anywhere,\n   also where no camera looked",
             "VGGT / CUT3R / Point3R:\n   only 0.17-0.23 F1 on\n   unseen surface"], INK, "#f3f5f8")
    bullets(fig, x0, 0.08, wl, 0.37, "Do poses matter? Yes",
            ["4 posed views ≈ 8 raw\n   DINOv2 views (MAE 0.818\n   vs. 0.815)",
             "pose code alone lowers\n   the error at every K"], C["ours"], C["arch_bg"])
    xr = 0.245
    arch = Image.open(MAIN / "Pose_Cross_Attn_Architecture.png")
    arch = arch.crop((0, 0, arch.size[0], int(arch.size[1] * 0.915)))
    res = Image.open(MAIN / "Pose_Cross_Attn_Architecture_results.jpeg").crop((0, 98, 1600, 668))
    wr = 0.975 - xr
    # both images stacked must fit between TOP and the footer
    hsum = lambda w: w * (W / H) * (arch.size[1] / arch.size[0] + res.size[1] / res.size[0])
    while hsum(wr) > TOP - 0.06:
        wr -= 0.005
    xr = 0.975 - wr
    h1 = put(fig, arch, xr, TOP, wr)
    put(fig, res, xr, TOP - h1 - 0.012, wr)
    fig.text(x0 + 0.012, 0.095, "549 ARKitScenes scans, 3 seeds.  Trained with\nK ≤ 8, so K = 16 is out of distribution.",
             fontsize=8, color=SOFT, va="bottom", linespacing=1.4)
    pdf.savefig(fig, dpi=300); plt.close(fig)


# ------------------------------------------------------------------ 2  our approach
def slide_approach(pdf):
    fig = M.slide("OUR APPROACH", "Poses matter, so the student gets cameras and distilled depth",
                  "Pose + intrinsics → a camera ray per patch     ·     LiDAR depth distilled → each patch placed in 3D",
                  2, C["ours"])
    img = Image.open(MAIN / "depth_architecture_final_version.png")
    h = 0.815 - 0.04
    w = min(width_for(img, h), 0.95)
    put(fig, img, (1 - w) / 2, 0.815, w)
    pdf.savefig(fig, dpi=300); plt.close(fig)


# ------------------------------------------------------------------ 3  results
def slide_results(pdf):
    S = json.loads((ROOT / "results" / "paper" / "stats.json").read_text())
    g = [S["claim1"][b]["f1"]["mean"] for b in ("vggt", "cut3r", "point3r")]
    c2 = S["claim2"]
    fill = sorted(c2[m]["fill"]["mean"] * 100 for m in ("mix_vggt", "mix_cut3r"))
    fig = M.slide("RESULTS", "Our pipeline lifts every architecture; our attention fills the most hidden surface",
                  "", 3, C["pipe"])
    f1, f2 = pdf_img("fig_claim1"), pdf_img("fig_claim2")
    wl = 0.775
    hsum = lambda w: w * (W / H) * (f1.size[1] / f1.size[0] + f2.size[1] / f2.size[0])
    while hsum(wl) > TOP - 0.1:
        wl -= 0.005
    xl = 0.02
    label(fig, xl + 0.01, TOP - 0.02, "Claim 1 · same architecture: conventional vs. our pipeline", C["pipe"])
    h1 = put(fig, f1, xl, TOP - 0.025, wl)
    y2 = TOP - 0.025 - h1 - 0.03
    label(fig, xl + 0.01, y2, "Claim 2 · our pipeline + depth distillation fixed;  only the cross-view mixer is swapped "
          "(VGGT / CUT3R / Point3R-style vs. ours)", C["ours"])
    put(fig, f2, xl, y2 - 0.005, wl)
    xr = xl + wl + 0.01
    wr = 0.98 - xr
    bullets(fig, xr, 0.465, wr, 0.355, "Claim 1",
            ["Same architecture:\n   conventional vs. our\n   pipeline (near-hidden\n   voxel distillation)",
             f"F1 +{min(g):.2f} to +{max(g):.2f}\n   at k = 10, 20/20 rooms",
             "AUC 0.53 → 0.75"],
            C["pipe"], C["pipe_bg"], fs=11)
    fv = {m: c2[f"mix_{m}"]["fill"]["mean"] * 100 for m in ("vggt", "cut3r", "point3r")}
    fc = c2["mix_cut3r"]["f1"]
    bullets(fig, xr, 0.08, wr, 0.355, "Claim 2",
            ["Same pipeline,\n   only the mixer differs",
             f"+{fv['cut3r']:.1f}-{fv['vggt']:.1f} pts hidden surface",
             "Linear cost in k"],
            C["ours"], C["arch_bg"], fs=11)
    pdf.savefig(fig, dpi=300); plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    M.style()
    with PdfPages(OUT) as pdf:
        slide_problem(pdf)
        slide_approach(pdf)
        slide_results(pdf)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
