# `results/`: saved outputs

Small, versioned outputs that the paper's numbers, tables and figures are built from. Bulky per-room data and
model weights are not here (`data/processed/`, `checkpoints/`; both gitignored).

| Folder | Written by | Content |
|---|---|---|
| [`paper/stats.json`](paper/stats.json) | `experiments/paper_stats.py` | **every number in the paper**: means, std, bootstrap CIs, sign tests, Holm-corrected p-values |
| [`fair_eval/`](fair_eval/) | `experiments/*.py` | `frames_curve.json` (Protocol A), `test.jsonl` / `new.jsonl` (Protocol B, one line per room × k × seed), `ablation_curve.json`, `bench_mixers.json`, `attn_truncation_k*.json`, `teacher_stats.json`, `depth_eval.json`, `arch_stress.json`, `tuned.json` (thresholds tuned on training rooms), `summary.json`, `sets_table.txt`, and `*.npz` data caches for figures |
| [`performance/<model>/`](performance/) | `eval/evaluate.py` | full-room protocol per model, k = 1..100, 20 test rooms: `metrics.csv` (per room and k), `summary.json`, `split.json` (train / test rooms), `rooms/<vid>.json`, `<model>_performance.png` (R(k) vs. control B(k), oracle G(k), counting O(k)) |
| [`performance/sota_vggt_w518/`](performance/sota_vggt_w518/) | `eval/sota_vggt.py` | VGGT-1B (zero-shot) on the same protocol |
| [`sota/`](sota/) | `eval/sota_vggt.py`, `eval/sota_faithful.py` | occupied-voxel caches of point-based methods: `vggt/` (VGGT-1B, first-k frames), `<vggt,cut3r,point3r>_faithful_random[_truepose]/` (conventional baselines on Protocol B frames, own / true cameras) |
| [`coverage/`](coverage/) | `analysis/coverage_analysis.py` | `curves.png` (frames needed to see a room), `summary.csv` |
| [`analysis/10_octree/`](analysis/10_octree/) | `analysis/visualize_pipeline.py` | label-pipeline walkthrough on one frame (photo → depth → mesh → voxels; seen vs. hidden) |
| [`training/dinov2_geostream/`](training/dinov2_geostream/) | `eval/train_geo.py` | training curves of ablation row (d) |

Models included in `performance/`: `dinov2` (a), `dinov2_depth_distill` (b), `dinov2_vggtmini` (c),
`dinov2_geostream` (d), `dinov2_depth_ae` (e), `dinov2_depth_fuse` (**ours**, f), and the controlled mixers
`dinov2_mix_{vggt,cut3r,point3r}`.

Rebuild everything derived from these files: `python experiments/paper_stats.py && python experiments/paper_tables.py && python experiments/paper_figures.py`.
