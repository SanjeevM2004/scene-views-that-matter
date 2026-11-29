# Experiment 1b: does predicting unseen views give a latent that knows hidden geometry?

**Question.** Train an SRT-style model (Sajjadi et al., CVPR 2022) in frozen DINOv2 feature space: from K posed views, predict the DINOv2 features of held-out views. Then ask whether its set-latent z, built from K views, says more about **geometry the K views did not see** than the raw DINOv2 features of the same K views.

**Why the change from exp1.** Exp1 predicted one CLS vector per view and scored object presence. That metric is mostly solved by recognising the room type: unseen objects already scored about 0.70 AP from raw views. Our teammate's probes point the same way: semantics saturate with frozen DINOv2, and geometry is where the methods differ. Their evaluation covers observed space only.

**Design rule (70/30).**
- About 70% is taken unchanged from SRT: ray embedding, reference-camera frame and camera-ID embedding, a set-latent that is not compressed, a pose-queried cross-attention decoder, held-out targets, and SRT's probe protocol (freeze the encoder, train a new decoder).
- About 30% is new: DINOv2 patches in place of the CNN, DINOv2 features as the target, and geometry on unseen regions as the evaluation.
- Depth is used **only for evaluation**, never as an input or training target. A depth target is an ablation.

## Claims, tested in this order (each step is a gate)
1. **Something is unseen** (step 1): held-out views contain a real share of geometry that K context views don't see, and our depth and pose handling is correct.
2. **There is a gap** (step 2): a fixed probe on raw DINOv2 patches + ray embeddings predicts unseen-cell depth clearly worse at K=4 than at K=24.
3. **SRT works here** (step 3): on held-out views, the SRT-DINOv2 model beats copying the nearest camera and averaging the context. Start with many context views, the same K as the pool or K=8, and **decrease K step by step** once it works. SRT itself only used a fixed K (5) and was trained on 1M+ scenes; we have 4.5k scans, so this is the main risk.
4. **The latent closes the gap** (step 4): same probe on z vs raw features at equal K, plus untrained-z and raw+z controls.

## Step 1: pilot depth, depth/pose check, seen/unseen coverage (CPU only)
Code: `mvfp/depth.py` (numpy + Pillow), `scripts/exp1b_fetch_depth.py`, `scripts/exp1b_depth_check.py`, `scripts/exp1b_coverage.py`, `tests/test_exp1b.py` (a synthetic room with ray-cast depth and rolled cameras).

Run on the HPC CPU node, from the repo root:
```
bash slurm/exp1b_step1.sh 2>&1 | tee /scratch/$USER/exp1b_step1.log
```
This runs the tests, then fetches `lowres_depth` + `confidence` (+ mesh, for later) for the 32 manifest views of 200 Training + 100 Validation scans, then the check, then the coverage table.

Conventions:
- Depth is uint16 mm, z-depth, in the raw sensor frame.
- Manifest poses are un-rotated by `rot_k` for geometry.
- Cells are 32×32 raw pixels = the DINOv2 16×12 grid pooled 2×2, giving 6×8 landscape or 8×6 portrait, stored upright and row-major.
- Seen = the point projects into a context view and agrees with its depth within 2 cm + 2%, the same rule as `analysis/coverage_analysis.py`.
- 8 target views per scan, fixed and seeded. Context subsets are drawn from the other 24 views, with K ∈ {2, 4, 8, 16, 24} and 5 draws each. The subsets are saved and reused for every later model.

**Pass / decide:**
| Output | Expected | If not |
|---|---|---|
| Reprojection median error (nearest manifest view) | a few cm; the rotation-bug control several times worse | fix depth or rotation handling before anything else |
| Overlays `data/exp1b/check/overlay_*.png` | depth edges match image edges; grid lines up | same |
| Unseen cells at K=4 | ≥ ~20%, falling with K | the 32-view pool overlaps too much: change the pool (e.g. sample from the full video) |

## Results: step 1 (2026-11-29, HPC CPU node, pilot of 200 Training + 100 Validation scans)
- **Fetch:** 300/300 scans OK in 167 s. **The 3DOD zips contain no confidence maps**, so `--min-conf` has no effect. Validity is depth > 0 and ≤ 5 m, which keeps 99% of pixels.
- **Tests:** 6/6 pass on HPC.
- **Depth/pose check (30 scans): PASS.**
  - Median reprojection error into the nearest manifest view is **1.9 cm**; the rotation-bug control gives 31.5 cm.
  - Per scan, the median is 1.5–3.6 cm, and 56–75% of points fall within 5 cm. The tail is occlusion plus ARKit depth noise. Nearest-view baselines are 0.16–0.6 m.
  - The overlays are upright, depth edges match image edges, and the 8×6 portrait grid lines up.
- **Coverage** (% of valid target pixels/cells, mean ± sd over scans; tolerance 2 cm + 2%):

| fold | K | unseen px | out-of-view px | unseen cells |
|---|---|---|---|---|
| Training | 2 | 91.9 ± 6.9 | 84.5 ± 10.6 | 92.2 ± 7.1 |
| Training | 4 | **84.5 ± 9.6** | 72.4 ± 13.3 | 84.8 ± 9.9 |
| Training | 8 | 73.5 ± 13.8 | 54.2 ± 17.4 | 73.7 ± 14.4 |
| Training | 16 | 57.4 ± 17.9 | 33.2 ± 18.0 | 56.9 ± 19.0 |
| Training | 24 | 46.2 ± 20.0 | 21.7 ± 17.0 | 44.9 ± 21.5 |
| Validation | 2 / 4 / 8 / 16 | 91.4 / 84.5 / 72.4 / 54.9 | 83.8 / 72.2 / 53.4 / 30.9 | 91.5 / 84.7 / 72.4 / — |

- **Tolerance sensitivity** (first 100 scans, Training, unseen px at K = 2 / 4 / 8 / 16 / 24):
  - 2 cm + 2%: 91.9 / 84.5 / 73.5 / 57.4 / 46.2 (all 200 scans)
  - 5 cm + 3%: 90.2 / 81.0 / 67.8 / 49.3 / 37.3
  - 10 cm + 5%: 89.0 / 79.0 / 64.6 / 45.1 / 33.0
  - The out-of-view fraction ignores occlusion and doesn't depend on the tolerance, so it's a lower bound: 71% at K=4.

**Reading.**
- The gate passes by a wide margin. At K=4, about 70–85% of a held-out view is geometry the context views did not see, and this falls steadily with K.
- Even with all 24 other views, 33–46% stays unseen. The 32 farthest-point-sampled views point in very different directions (ceilings, floors, close-ups), so each view is fairly unique. The K=24 "ceiling" therefore still has hidden regions, so step 2 should compare unseen cells at matched K and treat K=24 as a reference, not as full information.
- The strict tolerance (2 cm + 2%) labels some actually-seen points as unseen, because depth noise between distant views exceeds 2 cm. Consider 5 cm + 3% for the step 2 labels; it changes K=4 by only about 3 points.
