"""LaTeX tables of the paper, written from results/paper/stats.json (+ results/fair_eval/depth_eval.json).

  python experiments/paper_stats.py && python experiments/paper_tables.py   ->  report/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "paper" / "stats.json").read_text())
DEP = json.loads((ROOT / "results" / "fair_eval" / "depth_eval.json").read_text())
TAB = ROOT / "report" / "tables"


def f(v, d=3, bold=False, std=True):
    if v is None:
        return "--"
    m, s = v[0], v[1]
    core = f"{m:.{d}f}".replace("0.", ".", 1) if abs(m) < 1 else f"{m:.{d}f}"
    core = f"\\textbf{{{core}}}" if bold else core
    if not std:
        return core
    ss = f"{s:.{d}f}".replace("0.", ".", 1)
    return f"{core}{{\\tiny$\\pm${ss}}}"


def A(m, k, met):
    return S["A"].get(m, {}).get(str(k), {}).get(met)


def B(m, k, g="test"):
    v = S["B"][g][str(k)].get(m)
    return v[:2] if v else None


# ------------------------------------------------------------------ table 1: main
def main_table():
    rows = []
    conv = (("VGGT", "vggt", "own", "vggt_f"), ("VGGT", "vggt", "true", "vggt_ft"),
            ("CUT3R", "cut3r", "own", "cut3r_f"), ("CUT3R", "cut3r", "true", "cut3r_ft"),
            ("Point3R", "point3r", "own", "point3r_f"), ("Point3R", "point3r", "true", "point3r_ft"))
    ks = (1, 3, 10, 20)

    def line(name, cams, ka, kb, best=()):
        cells = [name, cams]
        cells += [f(A(ka, k, "f1"), bold=(ka, "f1", k) in best) for k in ks]
        cells += [f(A(ka, 10, "fill"), bold=(ka, "fill") in best), f(A(ka, 10, "prec"), bold=(ka, "prec") in best)]
        cells += [f(B(kb, k), bold=(kb, "B", k) in best) for k in (5, 10, 20)]
        cells += [f(B(kb, 10, "new"), bold=(kb, "Bn") in best)]
        return " & ".join(cells) + r" \\"

    # best within our pipeline (by mean)
    ours_grp = ("mix_vggt", "mix_cut3r", "mix_point3r", "ours")
    best = set()
    for k in ks:
        best.add((max(ours_grp, key=lambda m: A(m, k, "f1")[0]), "f1", k))
    for met in ("fill", "prec"):
        best.add((max(ours_grp, key=lambda m: A(m, 10, met)[0]), met))
    for k in (5, 10, 20):
        best.add((max(ours_grp, key=lambda m: B(m, k)[0]), "B", k))
    best.add((max(ours_grp, key=lambda m: B(m, 10, "new")[0]), "Bn"))
    rows.append(r"\multicolumn{12}{l}{\emph{Conventional pipeline} (each model's own design, losses and training; no poses as input)} \\")
    for name, key, cams, kb in conv:
        rows.append(line(name, cams, f"{key}_{cams}", kb))
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{12}{l}{\emph{Our pipeline} (same mixer idea; our data pipeline, losses and readout; true poses as input)} \\")
    for name, ka in (("VGGT mixer", "mix_vggt"), ("CUT3R mixer", "mix_cut3r"), ("Point3R mixer", "mix_point3r")):
        rows.append(line(name, "true", ka, ka, best))
    rows.append(line(r"\textbf{Ours}", "true", "ours", "ours", best))
    rows.append(r"\midrule")
    rows.append(line("Position-only control", "true", "control", "control"))
    seen = " / ".join(f"{S['A_seen'][str(k)][0]:.2f}" for k in ks)
    body = "\n".join(rows)
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{\textbf{{Main results on held-out test rooms.}} Mean{{\tiny$\pm$std}} over rooms. \emph{{Protocol A}}: greedy first-$k$ frames,
scored on all surface no given frame saw (20 test rooms; seen surface share at $k{{=}}1/3/10/20$: {seen}).
\emph{{Protocol B}}: $k$ random frames (5 seeds per room), scored on what held-out test frames see and the given frames did not,
threshold-free ROC-AUC (chance $=0.5$); 20 test rooms and 15 further unseen rooms. Bold: best within our pipeline.
``own''/``true'': the conventional models are read out with their own predicted cameras or with the true cameras (VGGT: + true scale).
VGGT with its own cameras needs $k\ge2$. Conventional models output points, not probabilities, so their AUC is computed from a binary prediction.}}
\label{{tab:main}}
\setlength{{\tabcolsep}}{{3.2pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{ll cccc cc ccc c}}
\toprule
& & \multicolumn{{6}}{{c}}{{Protocol A: unseen surface (threshold tuned on validation rooms)}} & \multicolumn{{4}}{{c}}{{Protocol B: held-out views, AUC $\uparrow$}} \\
\cmidrule(lr){{3-8}} \cmidrule(lr){{9-12}}
& & \multicolumn{{4}}{{c}}{{F1 $\uparrow$}} & Fill $\uparrow$ & Prec. $\uparrow$ & \multicolumn{{3}}{{c}}{{test rooms}} & new rooms \\
\cmidrule(lr){{3-6}} \cmidrule(lr){{9-11}}
Architecture & Cams & $k{{=}}1$ & $k{{=}}3$ & $k{{=}}10$ & $k{{=}}20$ & $k{{=}}10$ & $k{{=}}10$ & $k{{=}}5$ & $k{{=}}10$ & $k{{=}}20$ & $k{{=}}10$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\end{{table*}}
"""
    (TAB / "main.tex").write_text(tex, encoding="utf-8")


# ------------------------------------------------------------------ table 2: claim 2 paired tests + cost
def claim2_table():
    def cell(x, d=3):
        sig = x["lo"] > 0
        m = f"{x['mean']:+.{d}f}".replace("0.", ".", 1)
        m = f"\\textbf{{{m}}}" if sig else m
        lo = f"{x['lo']:+.{d}f}".replace("0.", ".", 1)
        hi = f"{x['hi']:+.{d}f}".replace("0.", ".", 1)
        return f"{m} {{\\tiny[{lo}, {hi}]}} {x['wins']}/{x['n']}"

    mix = ("mix_vggt", "mix_cut3r", "mix_point3r")
    rows = []
    for met, lab in (("f1", "F1 (A)"), ("fill", "Fill (A)"), ("prec", "Prec. (A)")):
        rows.append(f"{lab} & " + " & ".join(cell(S["claim2"][m][met]) for m in mix) + r" \\")
    rows.append("AUC (A) & " + " & ".join(cell(S["claim2_aucA"][f"dinov2_{m}"]) for m in mix) + r" \\")
    for g, lab in (("test", "AUC (B, test)"), ("new", "AUC (B, new)")):
        rows.append(f"{lab} & " + " & ".join(cell(S["B"][g]["paired"][f"ours-{m}"]) for m in mix) + r" \\")
    c = S["cost"]
    cost = []
    for k in ("10", "40", "100"):
        cost.append(f"Time, $k{{=}}{k}$ (ms) & " + " & ".join(
            f"{c[m][k]['mix_ms']:.1f} vs. \\textbf{{{c['ours'][k]['mix_ms']:.1f}}}" if c["ours"][k]["mix_ms"] < c[m][k]["mix_ms"]
            else f"\\textbf{{{c[m][k]['mix_ms']:.1f}}} vs. {c['ours'][k]['mix_ms']:.1f}" for m in mix) + r" \\")
    tex = rf"""\begin{{table}}[t]
\centering
\caption{{\textbf{{Claim 2: ours vs.\ each mixer inside the same pipeline}} (only the cross-view mixer differs).
Per room, ours $-$ mixer averaged over $k$; mean, bootstrap 95\% CI over rooms, rooms won.
Bold: CI excludes 0. Bottom: mixer time per scene (mixer vs.\ ours; RTX 4060, bf16).}}
\label{{tab:claim2}}
\setlength{{\tabcolsep}}{{2.5pt}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{l ccc}}
\toprule
ours $-$ & VGGT mixer & CUT3R mixer & Point3R mixer \\
\midrule
{chr(10).join(rows)}
\midrule
{chr(10).join(cost)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    (TAB / "claim2.tex").write_text(tex, encoding="utf-8")


# ------------------------------------------------------------------ table 3: ablation
def ablation_table():
    rows = (("dinov2", "(a)", "Frozen DINOv2-S, views independent", "--", "--"),
            ("dinov2_depth_distill", "(b)", "Streaming slots, initial Gaussian geometry prior", "AE", "prefix"),
            ("dinov2_vggtmini", "(c)", "VGGT-style alternating attention", "KL", "100-view"),
            ("dinov2_geostream", "(d)", "Two-stream + scene memory", "KL", "100-view"),
            ("dinov2_depth_ae", "(e)", "(d) with depth-AE distillation", "AE", "100-view"),
            ("dinov2_depth_fuse", "(f)", r"\textbf{Ours}: (e) + geometry-prior attention", "AE", "threshold"))
    ab, fu = S["abl"], S["full"]
    keys = [r[0] for r in rows]
    best = {met: max(keys, key=lambda m: ab[m]["10"][met][0]) for met in ("f1", "fill", "prec", "auc")}
    bestk = {met: max(keys, key=lambda m: S["abl_kmean"][m][met][0]) for met in ("f1", "auc")}
    bap = max(keys, key=lambda m: fu[m]["R_ap@10"][0])
    lines = []
    for m, tag, desc, dep, tea in rows:
        dd = DEP.get(m)
        cells = [tag, desc, dep, tea,
                 f(ab[m]["10"]["f1"], bold=best["f1"] == m), f(ab[m]["10"]["fill"], bold=best["fill"] == m),
                 f(ab[m]["10"]["prec"], bold=best["prec"] == m), f(ab[m]["10"]["auc"], bold=best["auc"] == m),
                 f(S["abl_kmean"][m]["f1"], bold=bestk["f1"] == m), f(S["abl_kmean"][m]["auc"], bold=bestk["auc"] == m),
                 f(fu[m]["R_ap@10"], bold=bap == m), str(fu[m].get("k95_ap", "--")),
                 f(dd["absrel"]) if dd else "--"]
        lines.append(" & ".join(cells) + r" \\")
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{\textbf{{Ablation: the history of the method}} (20 test rooms, Protocol A; mean{{\tiny$\pm$std}} over rooms).
Depth: supervised histogram KL vs.\ distillation of the frozen depth autoencoder (AE). Teacher: frames seen by the EMA teacher
(``100-view'' = all pool frames, BYOL at ray points; ``prefix'' = adaptive greedy prefix; ``threshold'' = the student's frames
plus the frames that see the asked near-hidden voxels, \cref{{sec:pipeline}}). ``mean $k$'' = per-room mean over $k\in\{{1,2,3,5,10,20\}}$.
AP: full-room probe average precision on all labelled voxels. $k_{{95}}$: the proposal's metric, first $k$ at which AP reaches 95\% of its value at
$k{{=}}100$ (geometry alone, i.e.\ counting what is observed, needs $k_{{95}}{{=}}{S['geo_k95_iou']}$). Depth abs-rel: 10 given frames, patch level, vs.\ LiDAR.}}
\label{{tab:ablation}}
\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{cl cc cccc cc cc c}}
\toprule
& & & & \multicolumn{{4}}{{c}}{{unseen surface, $k{{=}}10$}} & \multicolumn{{2}}{{c}}{{mean $k$}} & \multicolumn{{2}}{{c}}{{full room}} & depth \\
\cmidrule(lr){{5-8}} \cmidrule(lr){{9-10}} \cmidrule(lr){{11-12}}
& Model & Depth & Teacher & F1 $\uparrow$ & Fill $\uparrow$ & Prec. $\uparrow$ & AUC $\uparrow$ & F1 $\uparrow$ & AUC $\uparrow$ & AP@10 $\uparrow$ & $k_{{95}}$ & abs-rel $\downarrow$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}
"""
    (TAB / "ablation.tex").write_text(tex, encoding="utf-8")


# ------------------------------------------------------------------ appendix: F1/fill/prec at every k
def full_curve_table():
    ms = (("VGGT conv.\\ (own)", "vggt_own"), ("VGGT conv.\\ (true)", "vggt_true"), ("CUT3R conv.\\ (own)", "cut3r_own"),
          ("CUT3R conv.\\ (true)", "cut3r_true"), ("Point3R conv.\\ (own)", "point3r_own"),
          ("Point3R conv.\\ (true)", "point3r_true"), ("VGGT mixer", "mix_vggt"), ("CUT3R mixer", "mix_cut3r"),
          ("Point3R mixer", "mix_point3r"), ("\\textbf{Ours}", "ours"), ("Control", "control"))
    ks = (1, 2, 3, 5, 10, 20)
    blocks = []
    for met, lab in (("f1", "F1"), ("fill", "Fill"), ("prec", "Precision")):
        blocks.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{lab}}}}} \\")
        for name, m in ms:
            blocks.append(name + " & " + " & ".join(f(A(m, k, met)) for k in ks) + r" \\")
        blocks.append(r"\midrule")
    blocks = blocks[:-1]
    tex = rf"""\begin{{table}}[h]
\centering
\caption{{Protocol A at every $k$ (20 test rooms, mean{{\tiny$\pm$std}}).}}
\label{{tab:fullcurve}}
\setlength{{\tabcolsep}}{{2pt}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{l cccccc}}
\toprule
& $k{{=}}1$ & $k{{=}}2$ & $k{{=}}3$ & $k{{=}}5$ & $k{{=}}10$ & $k{{=}}20$ \\
\midrule
{chr(10).join(blocks)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    (TAB / "fullcurve.tex").write_text(tex, encoding="utf-8")


def full_room_table():
    runs = (("Frozen DINOv2", "dinov2"), ("(b) streaming prior", "dinov2_depth_distill"), ("(c) VGGT-style, old", "dinov2_vggtmini"),
            ("(d) two-stream, KL", "dinov2_geostream"), ("(e) two-stream, AE", "dinov2_depth_ae"),
            ("VGGT mixer", "dinov2_mix_vggt"), ("CUT3R mixer", "dinov2_mix_cut3r"), ("Point3R mixer", "dinov2_mix_point3r"),
            ("\\textbf{Ours}", "dinov2_depth_fuse"))
    fu = S["full"]
    lines = []
    for name, r in runs:
        e = fu[r]
        lines.append(" & ".join([name] + [f(e.get(f"R_ap@{k}")) for k in (1, 5, 10, 20)] +
                                [f(e.get("R_unseen@10")), f(e.get("R_obj_auc@10")), str(e.get("k95_ap", "--")),
                                 f"{e['tau_ap']:.2f}" if "tau_ap" in e else "--"]) + r" \\")
    e = fu["dinov2_depth_fuse"]
    lines.append(r"\midrule")
    lines.append(" & ".join(["Position-only control"] + [f(e.get(f"B_ap@{k}")) for k in (1, 5, 10, 20)] + ["--"] * 4) + r" \\")
    tex = rf"""\begin{{table}}[h]
\centering
\caption{{Full-room probe metrics (all labelled voxels, \texttt{{evaluate.py}}; 20 test rooms). AP at $k$ given frames; IoU on
voxels no frame saw; object AUC; the proposal's $k_{{95}}$ and $\tau$ from $A(k)=A_\infty(1-e^{{-k/\tau}})$.}}
\label{{tab:fullroom}}
\setlength{{\tabcolsep}}{{2pt}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{l cccc cc cc}}
\toprule
& \multicolumn{{4}}{{c}}{{AP $\uparrow$}} & unseen & object & & \\
\cmidrule(lr){{2-5}}
Model & $k{{=}}1$ & $k{{=}}5$ & $k{{=}}10$ & $k{{=}}20$ & IoU@10 & AUC@10 & $k_{{95}}$ & $\tau$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    (TAB / "fullroom.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    main_table(); claim2_table(); ablation_table(); full_curve_table(); full_room_table()
    print("wrote", sorted(p.name for p in TAB.glob("*.tex")))
