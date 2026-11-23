# Experiment 1: multi-view feature prediction

**Question.** If a scene encoder is trained to predict what *unseen* camera
views look like, in frozen DINOv2 feature space, does its latent z_K carry more
scene information than the K raw views it was built from?

## Model (`mvfp/model.py`)
- Frozen DINOv2-B CLS per view, precomputed.
- Context path: K views → LayerNorm + Linear 768→384, plus a pose code (MLP on translation + 6D rotation, in a frame built only from the context cameras) → 4-layer transformer with 8 learned latent tokens → z [B, 8, 384].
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

## Pipeline
| step | script | where | cost |
|---|---|---|---|
| 0 | download ARKitScenes 3DOD (frames, poses, boxes) | CPU / data-transfer node | 0 GPU h |
| 1 | `prep_arkitscenes.py --inspect 20`, then the full run | `n2c48m24` (CPU) | 0 GPU h |
| 2 | `extract_features.py` | 1× L4 | ~1 GPU h (estimate) |
| 3 | `train_predictor.py` + 3 probe modes, per seed | 1× L4 | ~1–2 GPU h per seed (estimate) |

Three seeds come to roughly 5–8 GPU hours out of the 300 allocated.

### Conventions to verify on real data (step 1, `--inspect`)
These are taken from ARKitScenes documentation and are **unverified** on our copy:
1. Directory layout and file names (`*_frames/lowres_wide*`, `*_3dod_annotation.json`).
2. Whether `.traj` is world→camera (we invert it), and whether the camera uses the OpenCV or OpenGL convention. `--inspect` prints the fraction of boxes that fall inside the camera frustum under each; pick the higher one.
3. Gravity axis: detected from data and expected to be one value for all scans. The upright rotation is checked against `sky_direction`.
4. Box `normalizedAxes` orientation. This affects visibility only, not labels.

## Local checks (no real data)
```
python -m pytest tests -q
python scripts/make_synthetic.py --out data/synthetic --n-scans 300
python scripts/train_predictor.py --config configs/exp1.yaml --set features_dir=data/synthetic out_dir=runs/smoke train.steps=300 train.eval_every=150 data.num_workers=0
python scripts/train_probe.py --config configs/exp1.yaml --mode raw --out runs/smoke/probe_raw.json --set features_dir=data/synthetic probe.epochs=3 data.num_workers=0
```
Synthetic data checks the plumbing only. Don't draw conclusions from it.
