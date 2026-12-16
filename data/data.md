# Data: ARKitScenes, room splits and room packs

This page explains which data the paper uses, how to download it, how it is turned into **room packs**,
and what every file contains. No data is stored in this repository: `data/raw/` and `data/processed/` are
gitignored, and ARKitScenes must be downloaded from Apple under its own license.

## 1. Dataset

[ARKitScenes](https://github.com/apple/ARKitScenes) (Baruch et al., NeurIPS 2021 Datasets track) was captured with
an iPad Pro. We use its **3D object detection (3DOD)** subset. Each video has:

| Item | Format | Used for |
|---|---|---|
| RGB frames (`lowres_wide/`) | 256 × 192 PNG, stored rotated (see `sky_direction`) | model input |
| Depth (`lowres_depth/`) | uint16 PNG, **millimetres**, LiDAR + network fill-in, aligned with RGB | labels; depth-autoencoder target (**training rooms only**) |
| Intrinsics (`lowres_wide_intrinsics/*.pincam`) | `w h fx fy cx cy` | model input (camera rays) |
| Trajectory (`lowres_wide.traj`) | `ts ax ay az tx ty tz`, axis-angle + metres, **world-to-camera** | model input (poses, inverted to camera-to-world) |
| Mesh (`*_3dod_mesh.ply`) | ~30 MB per room | voxel labels |
| 3D boxes (`*_3dod_annotation.json`) | oriented boxes, 17 furniture classes | object-level evaluation only |

There are no depth-confidence maps in 3DOD.

## 2. Our split (`data/splits.json`)

ARKitScenes has 5,047 3DOD videos (4,496 Training, 551 Validation). Several videos can show the same physical
space (`visit_id`), so **we split by space**: all videos of one space are in the same split. The official split
puts one visit (381879) in both Training and Validation; `download_arkitscenes.py` moves that whole visit to
Validation. We then keep **one video per space**.

| Group | Rooms | Official split | Role |
|---|---|---|---|
| `train` | 200 | Training | trains every model; fits every probe (64 fit + 16 validation rooms drawn from these) |
| `test`  | 20  | Validation | the held-out test rooms of every table and figure |
| `new`   | 15  | Validation | extra unseen rooms, **never used during development** (Protocol B "new rooms") |

The exact video ids are in [`splits.json`](splits.json). No model or probe ever reads a test or new room's
depth or labels during training; the training scripts assert this.

## 3. Download and pack

```bash
python data/prepare_paper_data.py                  # all 235 rooms: download, then build packs
python data/prepare_paper_data.py --groups test    # only the 20 test rooms (enough to evaluate checkpoints)
python data/prepare_paper_data.py --delete_raw     # remove each raw video after its pack is built
```

`prepare_paper_data.py` just calls the two scripts below with the ids from `splits.json`. You can also call them yourself:

```bash
python data/download_arkitscenes.py --dry_run                         # list sizes only
python data/download_arkitscenes.py --video_ids 48018381 47333937     # chosen videos
python data/download_arkitscenes.py --split Training --one_per_space --seed 0 --limit 200   # a random 200-space subset
python data/build_room_packs.py --split Validation                    # pack all downloaded Validation videos
python data/build_room_packs.py --split Training --delete_raw
```

- `download_arkitscenes.py` uses only the Python standard library. It fetches Apple's metadata, builds the
  space-wise split, downloads in parallel, retries, resumes, extracts safely, and writes
  [`manifests/arkitscenes_3dod.csv`](manifests/arkitscenes_3dod.csv)
  (columns `video_id, visit_id, space_group, sky_direction, fold, split, moved, status`). It stops if free disk
  space falls below `--min_free_gb`.
- `build_room_packs.py` turns each video into a small room pack (below), so the raw video can be deleted.

**Disk.** A raw 3DOD video is about 100 MB (the 551 Validation videos are 55 GB). A room pack is about 33 MB.
The 235 packs of the paper take about 8 GB.

Raw layout:

```
data/raw/arkitscenes/3dod/<Training|Validation>/<video_id>/
    <video_id>_3dod_annotation.json   <video_id>_3dod_mesh.ply
    <video_id>_frames/lowres_wide/*.png   lowres_depth/*.png   lowres_wide_intrinsics/*.pincam   lowres_wide.traj
```

To look at one frame and its depth (raw depth PNGs look black in normal viewers):
`python analysis/view_depth.py 42446535 --frame 179`.

## 4. Room packs (`data/processed/packs/<video_id>/`)

How a pack is built:

1. **Voxels.** Mesh vertices are binned into 10 cm voxels.
2. **Visibility.** Each voxel centre is projected into each frame. A frame *sees* the voxel if it lands in the image,
   lies 0.1 to 5 m away, and agrees with the depth map there (|z − D| < 0.02 + voxel + 0.02·z). This is the
   occlusion test.
3. **Frame pool.** The 100 frames that together see the most voxels are picked greedily (lazy greedy maximum
   coverage, within (1 − 1/e) of optimal) and **stored in greedy order**. So "the first k frames of the pool" is
   the greedy k-view set. The pool sees about 97% of what the whole video sees
   ([coverage analysis](../analysis/README.md)).
4. **Labels.** `occ` = surface voxels seen by at least one pool frame (label 1). `free` = voxels a pool depth ray
   passed through (label 0). All other voxels are never observed and are never scored.

| File | Shape / type | Meaning |
|---|---|---|
| `pack.npz: names` | (100,) | pool frame file names, in greedy order |
| `pack.npz: R_c2w, C, intr` | (100,3,3), (100,3), (100,4) | camera-to-world rotation, camera centre (m), `fx fy cx cy` (px) |
| `pack.npz: voxel` | scalar | voxel size (0.10 m) |
| `pack.npz: occ, free` | (N_occ,3), (N_free,3) | labelled voxel centres (m) |
| `pack.npz: occ_vis_ptr/idx, free_vis_ptr/idx` | CSR lists | which labelled voxels each pool frame observes (gives the "what k views saw" oracle for any subset) |
| `rgb/`, `depth/` | 100 × PNG | the pool frames: RGB uint8 (192,256,3), depth uint16 mm (192,256) |
| `meta.json` | dict | `split`, `space_group`, `sky_direction`, `n_frames_video`, `pool_cov_of_all_frames`, counts |

Caches written later, on first use (all regenerable, safe to delete):

| File | Written by | Content |
|---|---|---|
| `feats_dinov2_vits14.npy` | `utils/extract_features.py` or `eval/evaluate.py` | frozen DINOv2-S tokens, float16 (100, 384, 14, 18) |
| `cls_dinov2_vits14.npy` | same | DINOv2 CLS tokens |
| `depth_hist32_14x18.npy` | `utils/depth.py` | per-patch 32-bin LiDAR depth histograms (**training rooms** for training; test rooms only on the evaluation side) |
| `depth_56x72.npy` | `utils/faithful.py` | resized depth targets for the re-implemented VGGT / CUT3R / Point3R |
| `depth_teacher64.npy` | `eval/train_depth_teacher.py` | frozen autoencoder codes z* (100, 64, 14, 18), training rooms |
| `objects.json` | `utils/object_eval.py` | 3D boxes in pack coordinates |
| `mesh_unseen_vox.npy` | `utils/object_eval.py` | mesh voxels no pool frame saw (counted as hidden surface for objects) |

Load a pack in code:

```python
import numpy as np
from utils.paths import PACKS
from utils.room import Room
room = Room(PACKS / "48018381", device="cpu", token_cache="dinov2_vits14")   # see utils/room.py
views = room.views(np.arange(10))      # the first 10 pool frames (greedy order): poses, intrinsics, tokens
seen_occ, seen_free = room.observed(np.arange(10))   # masks: which occ / free voxels those views saw
# room.X (N, 3) = labelled voxel centres (occupied first, then free), room.y (N,) = 1 occupied / 0 free
```

## 5. Pitfalls

- `.traj` poses are **world-to-camera**. Invert them (the readers in `utils/arkit.py` do).
- Frames are stored rotated. Backbones get upright frames (rotated by `sky_direction`); the token grid is rotated
  back so it lines up with the stored intrinsics (`utils/features.py`).
- Depth is millimetres, with 0 = invalid.
- On Windows the console is cp1252, so script output is kept ASCII.
