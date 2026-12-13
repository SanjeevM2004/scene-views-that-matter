# Experiment 1: multi-view feature prediction

**Question.** If a scene encoder is trained to predict what *unseen* camera
views look like, in frozen DINOv2 feature space, does its latent z_K carry more
scene information than the K raw views it was built from?

## Model (`mvfp/model.py`)
- Frozen DINOv2-B CLS per view, precomputed.
- Context path: K views → LayerNorm + Linear 768→384, plus a pose code (MLP on translation + 6D rotation, in a frame built only from the context cameras) → 4-layer transformer with 8 learned latent tokens → z [B, 8, 384].0
- Predictor: target pose code + query token → 2 layers that cross-attend to **z only** → Linear 384→768.
- Loss: Smooth-L1 against the target views' CLS, layer-normalized without learned parameters. Targets are frozen, so there's no EMA and no collapse.
- 11.4M trainable parameters at d=384 (an earlier estimate of ~5M was wrong). K is drawn from [2, 8] per batch, out of 16 views drawn from the 32 candidates per scan.

Strictly speaking this is masked *feature* prediction against a frozen target (MaskFeat-style) rather than JEPA with an EMA target encoder.

## Rows (`scripts/train_probe.py`, the same attentive probe on frozen tokens)
| mode | tokens | role |
|---|---|---|
| `raw` | K raw CLS [B,K,768] | baseline; `raw` at K=16 is the ceiling |
| `student` | z_K from `best.pt` | the method |
| `untrained` | z_K from a random-init encoder | shows gains come from the objective, not the architecture |

Metric: object-presence macro mAP over the 17 ARKitScenes classes, on the Validation fold (used as test), 5 fixed view subsets per scan. Also reported: seen/unseen AP, where a class counts as seen if it appears in at least one context view (frustum test, occlusion ignored).

Sanity check during training (`val_log.jsonl`): model loss vs `nearest` (copy the closest context camera's feature) and `ctx_mean` (the average of the context features). The model must beat **both**. `ctx_mean` is the harder of the two: on synthetic data it beat the model at K ≥ 4.

### Open design point: width d
The encoder projects 768 → d at its input, so feature variance outside the top-d directions can't be recovered by anything downstream. On synthetic data, where features are spread evenly across all 768 dimensions (a worst case), the d=384 model plateaued above `ctx_mean`. d=768 trained faster but was still slightly behind `ctx_mean` after 1200 CPU steps (K=4: 0.393 vs 0.380; K=8: 0.381 vs 0.349). `extract_features.py` prints how much of the real DINOv2 CLS variance the top 64…512 directions capture. **Rule: if d=384 captures less than about 95%, train with `--set model.d=768 model.enc_layers=2 model.mlp_ratio=2` (20.7M params).** Either way, check `ctx_mean` in the first real run before running more seeds.

**Pass criterion.** Student at K=4 beats raw at K=4 by more than the spread across 3 seeds, and closes a meaningful share of the gap to raw at K=16. **First check for headroom:** if raw K=4 is already close to raw K=16, stop and switch to patch tokens or ScanNet before tuning.

Caveat: the student is trained with K ≤ 8, so student at K=16 is out of distribution and only a reference point.

## Pipeline on NYU HPC Cloud Bursting
Everything lives in `/scratch/$USER`: the repo, the venv at `venvs/mvfp`, data at `arkitscenes/3dod`, and packed images at `arkit_packed`.

| step | script | where | cost / time |
|---|---|---|---|
| 0 | `slurm/download_parallel.sh` (16 workers; keeps frames, poses, intrinsics, boxes) | CPU session (`n2c48m24`) | 0 GPU h; ~45 scans/min, ~2 h for 5,047 scans |
| 1 | `prep_arkitscenes.py` | CPU session | 0 GPU h; minutes |
| 2a | `extract_features.py --pack-only` (decode, rotate, resize once) | CPU session | 0 GPU h |
| 2b | `slurm/02_extract.sbatch` (DINOv2-B, ~2.3k img/s, plus `inspect_features.py`) | 1× A100 | ~0.2 GPU h (estimate) |
| 3 | `slurm/03_train_probe.sbatch` (predictor plus the raw/untrained/student probes) | 1× A100 | under 1 GPU h per seed (estimate) |

`slurm/run_exp1.sh` chains steps 1–3: it waits for the download, then submits 2b and 3 with `afterok`.

**Run GPU work only as batch jobs that keep the GPU busy.** An interactive A100 session was shut down after 20 minutes of low GPU use while a download was running. That is why downloading and image decoding happen on the CPU node, and why training samples batches from features held on the GPU (`mvfp.data.DeviceViews`; the CPU DataLoader left the A100 at about 6% use).

### ARKitScenes conventions (verified on real scans, 2026-11-23)
1. **Layout:** `3dod/<Training|Validation>/<id>/<id>_frames/{lowres_wide,lowres_wide_intrinsics}/<id>_<ts>.{png,pincam}`, plus `lowres_wide.traj` and `<id>_3dod_annotation.json`. Images are 256×192, with about 500 frames per scan.
2. **Poses:** each `.traj` line is world→camera (angle-axis + translation); we invert it to camera-to-world and use OpenCV axes. Projecting one frame's depth into a frame 10 steps later gives a median depth error of **1.4–1.6 cm**. The three alternative interpretations give 26–45 cm.
3. **Gravity is +z.** The image-up direction implied by `sky_direction` averages to +z with 0.82–0.96 consistency in 13 of 14 scans, and reconstructed rooms are about 2.9 m tall along z. Guessing the up axis per scan from camera directions was unreliable, so `--up-axis` defaults to `+z`.
4. **Boxes: read `obbAligned`** (metres, same z-up frame as the trajectory). The sibling `obb` field is in centimetres in a y-up annotation frame; until 2026-12-08 the prep script read it, so per-view visibility was wrong (see the correction at the end).
5. **Image rotation comes from poses, not `sky_direction`.** Across the full set (5,035 scans), the per-frame rotations computed from poses agree within a scan for 98.4% of frames. They disagree with Apple's `sky_direction` in about 17% of scans (e.g. 415 `Down` scans need no rotation, and 64 `Up` scans need k=3). Raw-vs-rotated contact sheets show the pose-based rotation is upright in every disagreeing case checked, so the metadata is unreliable there.
6. `visit_id` is `NA` in `metadata.csv`, so the internal train/val split groups by scan, not by venue. The official Validation fold, used as the test set, is unaffected.

### Full dataset
- 5,047 scans downloaded (4,499 Training, 549 Validation), 0 failures; 12 scans skipped by prep (fewer than 32 frames), leaving **5,035** (4,486 Training, 549 Validation).
- Packed images: 17 GB in `/scratch/$USER/arkit_packed`.

### Pilot numbers (59 Training scans)
- *(Wrong visibility labels, see the correction at the end.)* Present classes visible in K random views (out of 32): 34.9% at K=2, 47.5% at K=4, 80.5% at K=8, 86.5% at K=16. Half the objects are unseen at K=4, so there is real headroom.
- CLS variance captured by the top-384 PCA directions: 96.7% (only 1,888 vectors, so this is optimistic). Recheck it on the full set before choosing d=384 over d=768.

## Local checks (no real data)
```
python -m pytest tests -q
python scripts/make_synthetic.py --out data/synthetic --n-scans 300
python scripts/train_predictor.py --config configs/exp1.yaml --set features_dir=data/synthetic out_dir=runs/smoke train.steps=300 train.eval_every=150 data.num_workers=0
python scripts/train_probe.py --config configs/exp1.yaml --mode raw --out runs/smoke/probe_raw.json --set features_dir=data/synthetic probe.epochs=3 data.num_workers=0
```
Synthetic data checks the plumbing only. Don't draw conclusions from it.

## Results: seed 0 (2026-11-23)
Object-presence mAP on the ARKitScenes Validation fold (549 scans, 5 fixed view subsets per scan). All rows use the same attentive probe on frozen tokens. This is one seed, so differences under about 0.01 may be noise.

| K | raw views | untrained d=384 | student d=384 | untrained d=768 | **student d=768** |
|---|---|---|---|---|---|
| 2 | 0.741 | 0.708 | 0.739 | 0.727 | **0.746** |
| 4 | 0.782 | 0.746 | 0.775 | 0.772 | **0.787** |
| 8 | 0.822 | 0.791 | 0.805 | 0.800 | 0.820 |
| 16 | 0.836 | 0.810 | 0.821 | 0.820 | 0.828 |

Predictor validation loss at K=4 (lower is better): model 0.266 vs copy-context-average 0.376 vs copy-nearest-camera 0.495. The prediction task itself is learned well.

**Reading (seed 0):**
- The objective adds information beyond the architecture: student beats untrained by 0.03 (d=384) and 0.015 (d=768) at K=4.
- **The student does not beat raw views.** At K=4, d=768 is +0.005 over raw and closes about 9% of the raw K=4 to K=16 gap (0.782 to 0.836), which is within single-seed noise. The pass criterion is not met yet.
- d=768 beats d=384 at every K, confirming the bottleneck warning (only 93.8% of feature variance fits in 384 dims).
- *(Wrong visibility labels, see the correction at the end.)* Unseen-object AP is about 0.70 for both raw and student at K=4. The probe already infers unseen objects from room-level context, and prediction adds nothing measurable there.

Cost: feature extraction about 4 min, each train+probe run about 11 min on one A100.

## Results: d=768, 3 seeds (2026-11-23)
`python scripts/summarize_exp1.py runs/exp1/d768`. Test mAP is the mean over seeds 0–2; ± is the std. Paired differences are taken against raw with the same seed, so the test view subsets are identical.

| mode | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw | 0.743 ± .002 | 0.781 ± .004 | 0.823 ± .001 | 0.843 ± .007 |
| untrained | 0.727 ± .000 | 0.772 ± .001 | 0.802 ± .002 | 0.821 ± .001 |
| student | 0.747 ± .003 | 0.784 ± .003 | 0.815 ± .004 | 0.825 ± .003 |
| raw + untrained | 0.744 ± .001 | 0.783 ± .002 | 0.823 ± .002 | 0.841 ± .004 |
| raw + student | 0.746 ± .001 | 0.784 ± .004 | 0.821 ± .005 | 0.839 ± .004 |

Paired difference vs raw (mean [min, max] over seeds):

| mode | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| student | +.005 [+.003, +.006] | +.003 [+.000, +.005] | −.008 [−.012, −.002] | −.018 [−.027, −.008] |
| raw + untrained | +.001 | +.002 | .000 | −.002 |
| raw + student | +.003 [+.002, +.005] | +.002 [−.001, +.006] | −.003 | −.004 |

*(Wrong visibility labels, see the correction at the end.)* Unseen-object AP at K=4: raw 0.699, student 0.701, raw+student 0.700.

**Conclusion of experiment 1:** the predictive objective is learned well (K=4 validation loss 0.266 vs 0.376 for the context average), but **it adds almost nothing for object presence**:
- The gain over raw views is +0.003 to +0.005 mAP at K ≤ 4 (consistent in sign at K=2, but tiny), against a 0.062 gap from K=4 to K=16.
- The fair test confirms it: adding z on top of the raw views gains about +0.001 to +0.003 over the capacity-matched control.
- At K ≥ 8 the student is worse than raw views. It was trained with K ≤ 8, so K=16 is out of distribution.
- **Likely cause: the metric.** Object presence is largely predictable from room type: unseen objects already reach about 0.70 AP from the raw views. Predicting a view's single CLS vector also mostly encodes room appearance. Neither the target nor the metric asks for *where* things are.

**Next (experiment 2):** a spatial target and a spatial probe.
- Target: the unseen view's 2×2 patch grid (already extracted in `patch2x2.npy`) instead of the CLS vector.
- Probe: **novel-view visibility**. Given z (or the raw views) and the pose of a held-out view, predict which classes that view sees (`vis.npy`). Raw views can't answer this without reasoning about where the camera is, which is exactly what a pose-conditioned scene representation should provide.

## Counting follow-up (2026-11-30): per-class instance counts, d=768, 3 seeds
`scripts/train_count_probe.py` (job `slurm/exp1_count.sbatch`). Setup:
- Same attentive probe, splits and fixed test view subsets as the presence probe.
- Poisson NLL on the 17 per-class counts.
- Scored on the Validation fold, 549 scans, 14,900 present (scan, class) pairs per K.
- Lower MAE is better. Mean ± std over seeds 0–2.

**MAE on present classes** (|predicted − true count|, classes with ≥ 1 instance):

| mode | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| mean (no views, training-mean count) | 1.181 | 1.181 | 1.181 | 1.181 |
| raw CLS | 0.906 ± .008 | 0.864 ± .005 | 0.815 ± .008 | 0.790 ± .011 |
| raw 2×2 patches | 0.898 ± .001 | 0.851 ± .004 | 0.805 ± .006 | 0.759 ± .013 |
| untrained z | 0.917 ± .004 | 0.872 ± .003 | 0.826 ± .009 | 0.806 ± .010 |
| **student z** | **0.864 ± .008** | **0.818 ± .010** | **0.779 ± .001** | 0.760 ± .010 |
| raw + untrained | 0.895 ± .004 | 0.855 ± .004 | 0.804 ± .014 | 0.794 ± .005 |
| raw + student | 0.866 ± .010 | 0.822 ± .009 | 0.781 ± .008 | 0.761 ± .021 |

**Exact count accuracy on present classes** (rounded prediction = true):

| mode | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| mean | 0.193 | 0.193 | 0.193 | 0.193 |
| raw CLS | 0.405 | 0.421 | 0.446 | 0.470 |
| raw 2×2 | 0.404 | 0.432 | 0.459 | 0.475 |
| untrained z | 0.391 | 0.413 | 0.439 | 0.440 |
| student z | 0.444 | 0.456 | 0.464 | 0.472 |
| raw + untrained | 0.410 | 0.426 | 0.450 | 0.465 |
| raw + student | 0.441 | 0.448 | 0.463 | 0.473 |

**Paired difference in MAE vs raw CLS** (same seed, same test subsets; mean [min, max] over seeds; negative = better):

| mode | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw 2×2 | −0.007 [−.017, +.002] | −0.013 [−.015, −.011] | −0.010 [−.015, −.007] | −0.031 [−.049, −.009] |
| untrained z | +0.012 [+.007, +.021] | +0.009 [+.001, +.017] | +0.011 [+.001, +.029] | +0.016 [+.012, +.023] |
| **student z** | **−0.042 [−.048, −.037]** | **−0.045 [−.058, −.035]** | **−0.036 [−.044, −.029]** | −0.030 [−.033, −.025] |
| raw + untrained | −0.010 [−.014, −.005] | −0.008 [−.015, +.002] | −0.011 [−.018, −.006] | +0.004 [−.004, +.012] |
| raw + student | −0.040 [−.044, −.037] | −0.041 [−.055, −.030] | −0.034 [−.036, −.032] | −0.029 [−.038, −.017] |

*(Wrong visibility labels, see the correction at the end.)* Share of present classes not visible in any context view (class-level frustum test): 0.68 / 0.49 / 0.28 / 0.11 at K = 2 / 4 / 8 / 16.

**Reading.**
- **Few vs many views:** with raw CLS, the error falls from 0.864 (K=4) to 0.790 (K=16), and exact accuracy rises from 0.42 to 0.47. It's a real gap, though a moderate one.
- **The Exp1 encoder helps on counting**, unlike on presence:
  - The student beats raw at every K, in every seed (all [min, max] negative).
  - The untrained encoder is *worse* than raw, so the gain comes from the prediction objective, not the architecture.
  - In the matched-capacity test, raw + student beats raw + untrained by about 0.03 at K ≤ 8.
- **In view terms, the student needs about half the views:**
  - student K=2 (0.864) = raw K=4 (0.864)
  - student K=4 (0.818) ≈ raw K=8 (0.815)
  - student K=8 (0.779) beats raw K=16 (0.790)
  - At K=4 the student closes about 61% of the raw K=4 → K=16 gap (0.045 of 0.074). The student was trained with K ≤ 8, so K=16 is out of distribution.
- **2×2 patches help raw only a little** (−0.01 to −0.03), less than the student does.
- **The seen/unseen split here is confounded**, so I left it out of the reading. Classes visible in the views are the frequent, many-instance ones, which is why even the no-view `mean` row has a *higher* error on "seen" classes (1.37 vs 0.98 at K=4).

**Open confound, to rule out before claiming anything.**
- The student encoder receives the **camera poses**; the raw rows don't.
- The untrained encoder also gets poses and does worse, so poses passed through a random network don't help.
- But a trained network could use poses to avoid counting the same object twice across views. That would be a legitimate part of the representation, but it should be measured.
- The clean control is a **raw + pose** row: raw CLS plus the same pose code, with no prediction training.

### Pose-confound controls (2026-11-30, 3 seeds)
Expected readings, written in the commit message before running: raw + pose ≈ raw means poses alone don't explain the student's gain; raw + pose ≈ student means they do.

The two control rows:
- **raw + pose:** raw CLS plus a learned pose code. It uses the same `PoseEncoder` and context-normalised poses as the exp1 encoder (0.6M parameters), trained with the probe on counts.
- **supervised:** the exp1 encoder architecture from random init, trained end-to-end on counts at each K (20.7M parameters, encoder lr 3e-4). It's a reference for what direct count labels can reach, not a competitor.

| MAE on present classes | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw | 0.906 | 0.864 | 0.815 | 0.790 |
| raw + pose | 0.897 ± .005 | 0.849 ± .010 | 0.803 ± .017 | 0.777 ± .015 |
| **student z** (frozen, no count labels) | **0.864** | **0.818** | **0.779** | 0.760 |
| supervised (same architecture, trained on counts) | 0.843 ± .004 | 0.796 ± .011 | 0.763 ± .007 | 0.742 ± .004 |

Exact-count accuracy:
- raw + pose: 0.411 / 0.430 / 0.455 / 0.461
- student: 0.444 / 0.456 / 0.464 / 0.472
- supervised: 0.460 / 0.475 / 0.487 / 0.487

Paired differences in MAE (mean [min, max] over seeds):

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw + pose − raw | −0.008 [−.018, −.003] | −0.014 [−.020, −.006] | −0.012 [−.024, .000] | −0.012 [−.025, +.010] |
| **student − (raw + pose)** | **−0.034 [−.045, −.023]** | **−0.031 [−.051, −.015]** | **−0.025 [−.044, −.012]** | −0.017 [−.034, −.007] |
| supervised − (raw + pose) | −0.055 | −0.054 | −0.040 | −0.036 |
| student − supervised | +0.021 [+.011, +.030] | +0.023 [+.016, +.035] | +0.015 [+.007, +.022] | +0.018 [+.010, +.024] |

**Reading.**
1. **Poses help a little, but explain only part of the student's gain.** At K=4 the student is 0.045 better than raw. Giving the probe the poses recovers 0.014 of that (about 30%). The remaining 0.031 holds in every seed and at every K.
2. **The remainder comes from the view-prediction pretraining, not from the architecture.** The same architecture, untrained and frozen, is *worse* than raw (0.872 at K=4).
3. **The student closes about 58% of the gap between raw + pose and a fully supervised encoder** at K=4 (0.031 of 0.053), without ever seeing a count label. The supervised encoder stays better at every K (by about 0.02), as expected for a model trained on the task.
4. **The view-saving reading from the first counting run still holds after the pose control:** student K=4 (0.818) is still about equal to raw K=8 (0.815) and better than raw + pose K=8 (0.803 ± .017 is within noise of it).

**Limits.**
- One dataset (ARKitScenes), one task (17-class counts), one token type (CLS).
- The effects are moderate: about 0.03 MAE, about 3 points of exact accuracy.
- The raw + pose probe has one attention layer, while the student has 2 transformer layers. The *untrained* control rules out "more layers" as the explanation for frozen features, but a trained 2-layer model on raw + pose *is* the supervised row. So "pretraining helps" is shown relative to frozen raw features and pose-aware probes, not relative to supervised training.
- raw + pose overfits early at K ≥ 8 (best epoch 4–8 of 60) and has the largest seed spread.

## Correction (2026-12-08): per-view visibility labels were wrong
**Cause.** `prep_arkitscenes.py` read the box field `obb` (centimetres, y-up annotation frame) instead of `obbAligned` (metres, trajectory frame). Found on a sample scan where a sink in plain view was labelled not visible. Fixed, and `vis.npy` rebuilt for all 5,035 scans with `scripts/rebuild_vis.py`.

**Not affected:** class counts (recomputed, identical to `counts.npy`), presence, poses, training, overall mAP and count MAE, so the counting results and figure stand.

**Present classes visible in at least one of K views (test fold):**

| K | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| old (wrong) | 0.332 | 0.510 | 0.722 | 0.887 |
| corrected | 0.480 | 0.699 | 0.872 | 0.971 |

**Probes rerun with the corrected labels (seeds 0–2, jobs completed 2026-12-08).** Overall presence mAP and overall count MAE reproduce the original runs exactly at every K, for every row.

Share of present (scan, class) pairs not visible in any context view: 0.52 / 0.30 / 0.13 / 0.03 at K = 2 / 4 / 8 / 16.

**Object presence, AP, mean over 3 seeds** (higher is better):

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| seen: raw | 0.746 | 0.782 | 0.826 | 0.845 |
| seen: student z | 0.727 | 0.772 | 0.813 | 0.826 |
| unseen: raw | 0.551 | 0.453 | 0.301 | 0.139 |
| unseen: student z | 0.577 | 0.498 | 0.346 | 0.155 |
| unseen: raw + student | 0.574 | 0.491 | 0.342 | 0.149 |

Paired student − raw (mean [min, max] over seeds):

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| seen | −0.019 [−.022, −.013] | −0.009 [−.017, −.004] | −0.013 [−.016, −.008] | −0.019 [−.028, −.009] |
| unseen | +0.027 [+.022, +.031] | +0.045 [+.042, +.047] | +0.046 [+.034, +.052] | +0.016 [−.011, +.033] |

**This changes one earlier reading.** "Prediction adds nothing measurable on unseen objects" is wrong: with correct labels the student is better than raw on unseen classes at K ≤ 8 in every seed, and slightly worse on seen classes. The two nearly cancel in overall mAP, which is unchanged.
- **Not yet attributable to the training objective.** The student receives camera poses and raw does not, and the untrained and raw + pose controls were not run on this split.
- "Unseen" means outside every context view's field of view (any box corner inside counts as seen; occlusion ignored). At K=16 only 3% of pairs are unseen, so that column is noisy.

**Counting, MAE on present classes, mean over 3 seeds** (lower is better):

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| seen: raw | 1.034 | 0.917 | 0.843 | 0.795 |
| seen: student z | 0.985 | 0.875 | 0.804 | 0.765 |
| unseen: raw | 0.783 | 0.741 | 0.625 | 0.611 |
| unseen: student z | 0.748 | 0.688 | 0.611 | 0.590 |

The student is better than raw on both groups at every K in every seed. Seen and unseen MAE are not comparable with each other: visible classes tend to have more instances (the no-view `mean` row shows the same pattern, 1.31 vs 0.89 at K=4).

## Query probes (2026-12-13): where is each object, what would a new camera see (d=768, 3 seeds)
`scripts/train_query_probe.py`, labels from `scripts/extract_boxes.py` (corrected `obbAligned` boxes). Setup:
- One query probe for every row: queries cross-attend to the frozen tokens, 2 blocks.
- Same splits, and for `loc` the same test view subsets as the counting probe.
- Rows: raw CLS; raw + learned pose code; **pose only** (camera layout, no image features: the leak control); untrained encoder z; trained encoder z.

### Object location (`loc`)
Predict the 3D centre of every object that is the only instance of its class in the scan (about 9,155 test objects at K=4; 5,640 inside some context view's frustum, 3,515 in none). Frame: the encoder's context frame. The error is split along / across the ray from the nearest context camera that sees the object.

**Mean error (m), lower is better:**

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw | 1.970 | 1.936 | 1.916 | 1.904 |
| pose only | 2.028 | 1.945 | 1.894 | 1.857 |
| untrained z | 1.978 | 1.898 | 1.848 | 1.752 |
| raw + pose | 1.794 | 1.570 | 1.303 | **0.996** |
| **student z** | **1.707** | **1.469** | **1.272** | 1.115 |

**Share within 50 cm:**
- raw + pose: 0.100 / 0.158 / 0.267 / 0.436
- student: 0.132 / 0.206 / 0.289 / 0.377
- pose only: 0.026 / 0.024 / 0.032 / 0.034

**Paired student − (raw + pose), mean error (mean [min, max] over seeds):**

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| all objects | −0.088 [−.101, −.077] | −0.101 [−.128, −.087] | −0.031 [−.054, +.003] | +0.119 [+.112, +.128] |
| objects in some view | −0.098 | −0.079 | +0.007 | +0.131 |
| objects in no view | −0.081 [−.093, −.067] | −0.137 [−.174, −.112] | −0.206 [−.236, −.185] | −0.164 [−.260, −.072] |

**Objects inside some view: error along vs across the camera ray (m):**

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw + pose, along / across | 1.013 / 0.763 | 0.868 / 0.750 | 0.719 / 0.722 | 0.582 / 0.641 |
| student, along / across | 0.915 / 0.739 | 0.792 / 0.729 | 0.726 / 0.726 | 0.685 / 0.715 |

### New-view visibility (`vis`)
For 4 held-out views per scan, predict which classes each sees. AUC is computed only among classes present in the scan.

**ROC-AUC (present classes):**

| | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| raw | 0.784 | 0.786 | 0.795 | 0.797 |
| pose only | 0.758 | 0.744 | 0.745 | 0.752 |
| untrained z | 0.781 | 0.787 | 0.797 | 0.799 |
| raw + pose | 0.802 | 0.833 | 0.859 | **0.886** |
| **student z** | **0.812** | **0.838** | **0.866** | 0.884 |

- **Paired student − (raw + pose):** +0.010 [+.008, +.013] / +0.005 [+.004, +.007] / +0.006 [+.001, +.011] / −0.002 [−.008, +.004].
- **Paired student − untrained:** +0.031 / +0.051 / +0.069 / +0.085.
- **mAP (present classes):** student 0.575 / 0.642 / 0.685 / 0.726; raw + pose 0.548 / 0.629 / 0.668 / 0.727.

### Reading
1. **No leak through the camera layout.** Pose only is no better than raw, or worse, on both tasks (location error about 1.9 m at every K). Where cameras stand does not reveal where objects are.
2. **Both tasks need poses together with image features.** Raw (no poses) and the untrained encoder barely improve with K. Raw + pose and the student improve steadily.
3. **The trained encoder beats raw + pose with few views, and most clearly for objects no view saw.**
   - Location: better at K = 2 and 4 in every seed, tied at 8, worse at 16 (out of its training range, K ≤ 8).
   - For objects outside every view it is better at every K, by up to 0.21 m.
   - Visibility: a small but seed-consistent gain at K ≤ 8 (+0.005 to +0.010 AUC), a tie at 16.
   - The gain over the untrained encoder is large on both tasks, so it comes from the training objective.
4. **For the paper's "a pose fixes the ray, depth fixes the place": partly supported.**
   - With 2 views the error along the ray is clearly larger than across it (raw + pose 1.01 vs 0.76 m; student 0.92 vs 0.74 m).
   - As views are added, the along-ray error falls until it matches the across-ray error by K = 8. More posed views triangulate depth.
   - So depth along the ray is the larger missing piece **with few views**.
   - **But the across-ray error is not small either (about 0.7 m).** With one CLS token per image, the probe does not know where in the image the object is. A camera pose fixes the camera, not the ray to an object. The paper's per-patch rays address exactly this.
   - The claim should therefore read: poses alone, with global image tokens, fix neither the ray nor the depth. Per-patch rays fix the direction, and depth fixes the place.
   - A depth row (ground-truth depth per patch) was not run. It would show directly whether depth removes the along-ray part.
