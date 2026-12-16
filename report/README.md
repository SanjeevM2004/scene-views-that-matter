# `report/`: the paper

**[`main.pdf`](main.pdf)**: *Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views with
Depth-Distilled, Geometry-Prior Attention* (WACV 2027 template).

| Path | Content |
|---|---|
| `main.tex`, `main.bib` | LaTeX source and references |
| `tables/*.tex` | all tables, **generated** by `experiments/paper_tables.py` from `results/paper/stats.json` (do not edit by hand) |
| `figures/` | figures used by the paper: vector plots from `experiments/paper_figures.py` (`fig_*.pdf`), appendix figures from `experiments/plots/main/`, the coverage curve from `results/coverage/`, the architecture (`architecture.png`), the pose-study figures, and the original VGGT / CUT3R / Point3R figures (`sota/`) |
| `wacv.sty`, `ieeenat_fullname.bst` | conference style files |
| `proposal.pdf` | the original course-project proposal ("How Many Views Truly Matter?") |

Build: `cd report && latexmk -pdf main.tex` (or `tectonic main.tex`).

Where each claim comes from: see the map in [`experiments/README.md`](../experiments/README.md).
