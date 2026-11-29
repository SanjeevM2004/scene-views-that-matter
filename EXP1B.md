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

## Results
(to fill in after the HPC run)
