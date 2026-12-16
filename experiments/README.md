# `experiments/`: every number, table and figure of the paper

Each script reads trained models (`checkpoints/`) and room packs, writes **raw results** to `results/`, and the
paper scripts turn those results into numbers, tables and figures. The paper scripts (`paper_*.py`) need **only
`results/`**, so they run without data or GPU.

## Map: paper → script → result file

| Paper item | Script | Result file | Figure / table |
|---|---|---|---|
| Protocol A (first-k frames, all unseen surface): Table 1, Claim 1 curves | `frames_curve.py` (+ `--pipeline` for the mixers) | `results/fair_eval/frames_curve.json` | `fig_claim1`, Tables 1, 2, 4 |
| Protocol B (random frames, held-out views, AUC), test + new rooms | `fair_eval.py` | `results/fair_eval/{test,new}.jsonl` | Table 1 (right), Claim 1/2 tests |
| Ablation ladder (a)–(f) | `ablation_curve.py` | `results/fair_eval/ablation_curve.json` | Table 3, `fig_ablation` |
| Mixer cost vs. k | `bench_mixers.py` | `results/fair_eval/bench_mixers.json` | `fig_claim2` (d), Table 2 (bottom) |
| Attention mass kept by the 3D cells (6–7% vs. 0.1%) | `attn_truncation.py [k]` | `results/fair_eval/attn_truncation_k{10,20}.json` | Sec. 3.1 text |
| Teacher view-set size (34 frames on average) | `teacher_stats.py` | `results/fair_eval/teacher_stats.json` | Sec. 3.2 text |
| Test-room depth abs-rel | `depth_eval.py` | `results/fair_eval/depth_eval.json` | Table 3, Appendix D |
| Full-room metrics, k₉₅, τ | `eval/evaluate.py` per model | `results/performance/<model>/metrics.csv` | Table 5 |
| **All statistics** (means, bootstrap CIs, sign tests, Holm) | `paper_stats.py` | `results/paper/stats.json` | – |
| **All LaTeX tables** | `paper_tables.py` | `report/tables/*.tex` | Tables 1–5 |
| **Vector figures** (teaser, claims, ablation, BYOL teacher) | `paper_figures.py` | `experiments/plots/paper/*.{pdf,png}` | Figs. 1, 3, 4, 5, 10 |
| Hidden objects, example object, depth, completion vs. noise | `what_we_can_do.py --figs 1,2,3,4` (needs `qualitative.py --exp 4` first) | `plots/objects_k5.json`, `plots/noise_check_k5.json` | `plots/main/1_*`–`4_*` (Appendix) |
| Frame-by-frame room from above | `frame_by_frame.py --rooms 48018381,47333937` | – | `plots/main/9_*` (Appendix F) |

`paper_figures.py` also reads small data caches written by `arch_figure.py`, `make_slides.py` and
`depth_arch_figure.py` (`results/fair_eval/{arch_fig,slide_grid,byol_teacher,depth_arch}_*.npz`); those scripts are
kept for that reason. The paper's architecture figure itself is `report/figures/architecture.png`.

## Extra analyses (not in the paper, kept because they explain the results)

| Script | Question | Output |
|---|---|---|
| `fair_eval.py --phase plot` | Protocol B for every method across every decision threshold, and per-architecture conventional-vs-ours bars | `plots/main/6_fair_thresholds_*`, `7_fair_threshold_free_*`, `10_fair_{vggt,cut3r,point3r}_*`, `10_controlled_*` |
| `baseline_views.py` | each conventional baseline (own and true cameras) next to ours, frame by frame and from above | `plots/main/11_frame_by_frame_*`, `12_topdown_*` |
| `topdown.py` | the whole room from above, with objects and our depth back-projected | `plots/main/8_topdown_*` |
| `what_we_can_do.py --figs 5` | one held-out reference frame per method, objects found or missed | `plots/main/5_scene_*` |
| `arch_stress.py` | more frames than in training (k up to 100) and pose noise: does the mixer matter there? | `results/fair_eval/arch_stress.json` |
| `trained_objectives.py` | how well the model does on each of its own training objectives (depth, occupancy, BYOL) | `plots/trained/*.json` |
| `qualitative.py` | per-object visibility and predictions at k = 5 (feeds `what_we_can_do.py`) | `plots/objects_k5.json` |
| `make_slides_par.py` | the presentation | `slides/presentation.pdf` |

In the `6_`/`7_`/`10_` plots, the conventional baselines were run on 3 of the 5 random frame sets, so those
comparisons are paired on 3 sets (the titles say so).

## Reproduce the paper

After [data](../data/data.md) and [training](../eval/README.md#training):

```bash
# models + probes on the full-room protocol
for m in dinov2 dinov2_depth_distill dinov2_vggtmini dinov2_geostream dinov2_depth_ae dinov2_depth_fuse \
         dinov2_mix_vggt dinov2_mix_cut3r dinov2_mix_point3r; do
  python eval/evaluate.py --model $m --ks 1,2,3,4,5,7,10,15,20,30,40,50,70,100 --resume
done
python eval/sota_vggt.py --ks 2,3,5,10,15,20 --width 518          # VGGT-1B reference (qualitative figures)

# conventional baselines -> points (first-k for Protocol A, random for Protocol B; own and true cameras)
for b in vggt cut3r point3r; do for mode in firstk random; do for poses in own true; do
  python eval/sota_faithful.py --model ${b}_faithful --mode $mode --poses $poses --rooms test
done; done; python eval/sota_faithful.py --model ${b}_faithful --mode random --poses own --rooms new
python eval/sota_faithful.py --model ${b}_faithful --mode random --poses true --rooms new; done

# Protocol A
python experiments/frames_curve.py && python experiments/frames_curve.py --pipeline
python experiments/ablation_curve.py
# Protocol B (test and new rooms)
for g in test new; do
  python experiments/fair_eval.py --phase eval   --rooms $g     # ours, control, old-pipeline VGGT-style
  python experiments/fair_eval.py --phase points --rooms $g     # conventional baselines from their point caches
  python experiments/fair_eval.py --phase neural --rooms $g     # controlled mixers
done
# cost and diagnostics
python experiments/bench_mixers.py; python experiments/attn_truncation.py 10; python experiments/attn_truncation.py 20
python experiments/teacher_stats.py; python experiments/depth_eval.py
# numbers, tables, figures
python experiments/paper_stats.py && python experiments/paper_tables.py && python experiments/paper_figures.py
python experiments/qualitative.py --exp 4 && python experiments/what_we_can_do.py --figs 1,2,3,4
python experiments/frame_by_frame.py --rooms 48018381,47333937
```

Every step is resumable (per-room caches). Scripts write into `experiments/plots/` and `results/`. The paper copies
its figures into `report/figures/`.
