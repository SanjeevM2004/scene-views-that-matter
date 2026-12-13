# Repository guide (for people and coding agents)

**Read this before changing anything.** It explains how the repository is organised, how data flows
from raw videos to evaluation plots, and the rules every new piece of code must follow.

Research question: *how many views of a room does a model need before its representation of the room
stops improving?* Every model is scored the same way, on the same rooms, for k = 0..100 views.

---

## 1. Layout

| Folder | Holds | Rule |
|---|---|---|
| `data/` | preprocessing scripts (download, room packs) next to `raw/`, `processed/`, `manifests/` | data folders are gitignored, never commit data |
| `utils/` | shared, reusable functions (readers, geometry, voxels, view selection, metrics, room tensors, feature caching, plotting) | **any function that more than one script could use goes here** |
| `models/` | scene models, one file per model, all registered in `models/__init__.py` | every model subclasses `models.base.SceneModel` |
| `eval/` | evaluation (and, later, training) of models | model-agnostic, works for any registered model |
| `analysis/` | analysis and figure scripts that need no model (coverage, visualisations) | |
| `results/` | outputs: `coverage/`, `analysis/`, `performance/<model>/` | |

Every runnable script puts the project root on `sys.path` and imports like
`from utils.geometry import project`, `from models import get_model`. Run scripts from the project root:
`python eval/evaluate.py ...`.

---

## 2. Pipeline

```
raw video ──► room pack ──► cached tokens ──► model(k views) ──► probe ──► metrics + plot
 data/          data/          utils/            models/           eval/       results/performance/
```

| Stage | Command | Output |
|---|---|---|
| 1. Download (ARKitScenes 3DOD, split by physical space) | `python data/download_arkitscenes.py --one_per_space --seed 0 --limit 20` | `data/raw/arkitscenes/3dod/<split>/<video_id>/`, `data/manifests/arkitscenes_3dod.csv` |
| 2. Room packs | `python data/build_room_packs.py --split Validation` | `data/processed/packs/<video_id>/` |
| 3. Frozen tokens (optional, stage 4 does it on demand) | `python utils/extract_features.py --model dinov2` | `<pack>/feats_<token_cache>.npy` |
| 4. Evaluate a model | `python eval/evaluate.py --model dinov2` | `results/performance/<model>/` |
| 5. Compare evaluated models | `python eval/compare.py dinov2 dinov2_proj ...` | `results/performance/comparison.png` (+ `.json`) |
| (analysis) coverage of view-selection methods | `python analysis/coverage_analysis.py` | `results/coverage/` |
| (analysis) one-frame visual walkthrough | `python analysis/visualize_pipeline.py --vid 48018381 --frame_idx 395` | `results/analysis/<size>_octree/` |

### What a room pack contains (`data/processed/packs/<video_id>/`)

The pack replaces the raw video. Shapes below are for one typical room.

| Item | Shape / type | Meaning |
|---|---|---|
| `pack.npz: names` | (100,) | the 100 pool frames, **in greedy order** (first k = the greedy k-view set) |
| `R_c2w`, `C`, `intr` | (100,3,3), (100,3), (100,4) | camera-to-world rotation, camera centre (m), fx fy cx cy (px) |
| `voxel` | scalar | voxel size (0.10 m) |
| `occ` | (N_occ, 3) | centres of surface voxels seen by the pool: **label 1** |
| `free` | (N_free, 3) | centres of voxels a pool depth ray passed through: **label 0** |
| `occ_vis_ptr/idx`, `free_vis_ptr/idx` | CSR lists | which occ/free voxels each pool frame observes (gives the oracle for any view subset) |
| `rgb/`, `depth/` | 100 × (192,256,3) uint8, 100 × (192,256) uint16 mm | the pool frames |
| `meta.json` | | split, `space_group` (physical space), `sky_direction`, counts |
| `feats_<key>.npy` | (100, D, Gh, Gw) float16 | cached frozen tokens of one encoder, e.g. (100, 384, 14, 18) for DINOv2-S/14 |
| `objects.json` | list | annotated 3D object boxes (label, centre, axes, half sizes); written on first use from the raw `_3dod_annotation.json` |

How labels are made: mesh vertices → 10 cm voxels; each voxel centre is projected into each frame and
compared with the depth map (seen if |z − D| < 0.02 + s + 0.02·z). The pool is 100 frames picked
greedily to see the most voxels. Voxels never observed have no label and are never scored.

---

## 3. Models (`models/`)

A model maps k views of a room to **one map per view**, aligned with that view's camera:

```
images (k,3,H,W) --encode--> tokens (k,D,Gh,Gw) --forward(views)--> maps (k,out_dim,Gh,Gw)
```

`map[i]` at grid cell (r, c) describes what view i shows at that patch, after the model has combined
information from all k views. A model may use the images and camera poses. It must **never** use the
evaluation's 3D query points, labels, depth maps or meshes. How maps are read is fixed in `eval/` (§4).

```python
from models.base import SceneModel
from utils.room import Views     # tokens (k,D,Gh,Gw) | None, R (k,3,3), C (k,3), intr (k,4), idx (k,)

class MyModel(SceneModel):
    name = "my_model"            # registry name and results folder
    label = "My model"           # name shown in plots
    token_cache = None           # set a key ONLY if encode() is frozen (then tokens are cached per room)
    out_dim = 256                # channels of the output maps

    def encode(self, images): ...   # (B,3,H,W) in [0,1], upright -> (B,D,Gh,Gw)
    def forward(self, views): ...   # Views with k >= 1 -> (k, out_dim, Gh, Gw)
```

To add a model: create `models/my_model.py`, add it to `MODELS` in `models/__init__.py`, then run
`python eval/evaluate.py --model my_model`. **Nothing in `eval/` should need to change.**

Registered now:

| Name | What it is |
|---|---|
| `dinov2` | frozen DINOv2 tokens per view; views share nothing (baseline) |
| `dinov2_fusion` | + a small **trained** fusion module (`models/fusion.py`): 64 latents read all patches of all views (with camera rays), then write an update back into every patch; zero-initialised, so untrained = `dinov2`. Trained by `eval/train.py` |
| `dinov2_xattn` | + training-free cross-view attention: each token adds the attention-weighted average of its 8 most similar tokens in the other views (image tokens only) |
| `dinov2_depth_attention` | streaming visual/depth memories fused by depth-embedding attention and optional predicted-3D overlap bias; sensor-depth supervised embeddings and adaptive hidden-region EMA teacher (`eval/train_depth_attention.py`, `docs/depth_attention.md`) |

Both use the same frozen DINOv2 encoder (ViT-S/14 by default, `--variant vitb14` etc.) and share cached tokens.

Conventions: frames are given to `encode` upright (rotated by `sky_direction`); `utils/features.py` rotates
the token grid back so token (i, j) aligns with the original pixels and intrinsics. Tokens in `Views`
are in sensor orientation.

---

## 4. Evaluation (`eval/`)

`eval/evaluate.py` is the single, common evaluation. Keep it model-agnostic.

1. Rooms: train = `Training` split, test = `Validation` split. They are disjoint **physical spaces**
   (asserted). Never split by video.
2. The model is frozen. A **fixed readout** turns its maps into a feature for each 3D query point x
   (`eval/probe.py`): project x into each view (`utils/sampling.py`), read that view's map at the pixel,
   average over the views that see x, add the number of such views. A small **occupancy probe** is fitted
   on the train rooms: input = readout + where x is relative to the k cameras; output = P(occupied).
   The readout is the same for every model, so a model can only change what its maps contain.
3. A **position-only probe** (same probe, no model features) is fitted as a control.
   Probe recipe (identical for model and control): the 80 train rooms are split into 64 fit rooms and 16 validation
   rooms (by physical space; test rooms are never used); dropout 0.2 + weight decay; keep the weights with
   the lowest validation loss (early stopping); then pick the probe's decision threshold (P > t = occupied)
   that maximises IoU on the validation rooms. Without early stopping the DINOv2 probe memorised the train
   rooms (train IoU 0.52 vs. test 0.36).
4. On each test room, for k = 0..100 (views = first k pool frames):

| Curve | Meaning |
|---|---|
| R(k) | model + probe |
| B(k) | position-only control |
| O(k) | geometry: occupied exactly where the k views saw a surface (no probe, exact); defines geometric k* |

Metrics: IoU of occupied voxels (P > tuned threshold), F-score (0.2 m), **average precision** (threshold-free, so a
calibrated probe is not punished by the 0.5 cut), information `1 − CE_k/CE_0`, and IoU on voxels the k views
did **not** see (geometry scores 0 there). The plot's sixth panel shows **saturation**: each IoU curve
divided by its own value at k = 100, so curves with different ceilings are compared on how fast they
saturate (relative k*). k = 0 scores 0.

**Object metrics** (`utils/object_eval.py`, ARKitScenes 3D object boxes; same rule for every predictor):
an object's surface = its scanned mesh voxels (the labelled ones seen by the pool **plus** the few no pool
frame saw, `<pack>/mesh_unseen_vox.npy`; geometry can never count the latter, a model can predict them).
An object is **found** if ≥ 70% of its surface is predicted occupied **and** ≥ 50% of what is predicted
occupied within 30 cm of its box is real surface (so predicting "occupied" everywhere finds nothing).
Objects ≥ 70% seen by the k views are *visible*, the rest *hidden*. Reported: share of all
objects found (`obj_found`), of visible ones (`obj_visible`), of hidden ones (`obj_hidden`; oracle counting
always scores 0 here, a representation can infer them), and the threshold-free `obj_auc` (object surface
ranked above the air around it). This is the combined "seen + unseen" comparison of oracle vs. representation.

**Target ladder** (`eval/ladder.py`, full definitions in `docs/evaluation_pipeline.md`): every predictor is
scored at L1 room size, L2-L5 occupancy at 1 m / 50 cm / 20 cm / 10 cm (F-score@tau, tau = cell size),
objects found, O2 classes present, O3 counts, O4 class locations (50 cm), O5 semantic occupancy. A second
probe (semantic, 17 classes + other surface) is fitted with the same recipe. Figures:
`python eval/ladder_plot.py` -> `results/performance/ladder/` (pretrained and trained comparisons).
State of the art: VGGT-1B zero-shot (`eval/sota_vggt.py`) and a VGGT-style model trained on our data
(`dinov2_vggtmini`). Checkpoints live in `checkpoints/` (gitignored).

**The three k\*** (`python eval/kstar.py` → `results/performance/kstar.png` + `.json`): geometric (O(k)),
representational (frozen model, default `dinov2`), amortized (trained model, default `dinov2_geostream`),
and state of the art if available (`eval/sota_vggt.py`: VGGT, RGB frames only at test time; true poses used
only to align its output by one similarity transform; raw predictions cached in `results/sota/vggt/`).
k\* = first k reaching 95% of the curve's own final value; always read it together with the level reached.

Outputs in `results/performance/<model>/`: `<model>_performance.png` (raw mean thin, moving average bold,
±1 SE band), `metrics.csv` (per room, per k), `summary.json`, `split.json`, `probe_R.pt`, `probe_B.pt`.

Useful flags: `--variant`, `--run <name>`, `--kmax`, `--steps`, `--smooth`, `--no_control`, `--reuse_probe`,
`--ckpt <weights>`, `--ks 1,2,5,10,...` (score only these k), `--eval_rooms train` (in-sample check on the
training rooms; probe reused; outputs get the suffix `_train`).

### Training (`eval/train.py`, data from `utils/dataset.py`)

`python eval/train.py --model dinov2_fusion --steps 3000 --batch 16` trains on the **Training rooms only**,
self-supervised (labels are not loaded). Per batch of rooms, each room gives two view sets: *few* (1–10
views) and *all* (100 views). Loss = InfoNCE (few ↔ all of the same room is the positive pair; other rooms
are negatives; same physical space is never a negative) + λ·keep (the 100-view maps must stay close to the
original tokens). Outputs `results/training/<model>/`: `model.pt`, `log.csv`, `training_curves.png`,
`train_report.json` (room retrieval from few views, read-only on test rooms after training).

Data: `utils/dataset.py` has `FrameDataset` (one image per item: `image_id = "<video_id>/<frame>"`, image,
tokens, camera, voxels it sees) and `RoomDataset` (one room per item, padded view sets + mask).
`python utils/dataset.py` prints both structures.

Depth-attention experiment: `python eval/train_depth_attention.py --radius 0.6 --batch 2`.
Training-only observed surface voxels select the earliest teacher prefix covering a configurable
neighborhood of the student's observed surface. Its full observed union (including hidden surface)
and observed free voxels supervise occupancy; sensor-depth CE supervises depth embeddings, with EMA
geometry and BYOL feature distillation. This is supervised training, not label-free training.
`--teacher_mode full` is the 100-view teacher ablation. Keep radius/teacher ablations in separate `--run`
checkpoint folders. No evaluation labels, view pools, metrics, or readout rules are changed.

---

## 5. Rules

- Reusable functions go in `utils/`; models go in `models/`; train/test code goes in `eval/`. No `scripts/` folder.
- Do not change how labels, pools or metrics are computed without updating this file. All models must stay comparable.
- Never commit data, packs, raw videos or large checkpoints (`data/raw/`, `data/processed/` are gitignored).
- Script output must be ASCII (Windows consoles use cp1252).
- ARKitScenes facts: `.traj` poses are world-to-camera (invert them); depth PNGs are uint16 millimetres;
  13 of 20 sample rooms are not upright, so always use `sky_direction`.
- Environment: Python 3, PyTorch (CUDA optional), numpy, scipy, Pillow, matplotlib, OpenCV.
  DINOv2 loads through `torch.hub` (`facebookresearch/dinov2`), so the first run needs internet.
