# `utils/`: shared building blocks

Any function used by more than one script lives here. Scripts put the project root on `sys.path` and import
`from utils.<module> import ...`.

| Module | Content |
|---|---|
| [`paths.py`](paths.py) | project folders (`RAW_3DOD`, `PACKS`, `RESULTS`, `CHECKPOINTS`, manifest) |
| [`arkit.py`](arkit.py) | ARKitScenes readers: poses (world-to-camera → camera-to-world), intrinsics, meshes, boxes, `sky_direction` rotation |
| [`geometry.py`](geometry.py) | camera projection and the depth-based visibility (occlusion) test |
| [`voxels.py`](voxels.py) | voxel keys (one int64 per voxel) and free-space carving along depth rays |
| [`selection.py`](selection.py) | frame × voxel incidence matrix, lazy greedy view selection, baselines, coverage curves |
| [`room.py`](room.py) | `Room`: a room pack as tensors (voxels, labels, poses, tokens); `Views`: the k-view input of a model; `room_views` |
| [`dataset.py`](dataset.py) | torch datasets over room packs (frames, rooms with view sets), train / test split by space |
| [`hidden_targets.py`](hidden_targets.py) | **near-hidden questions** and the **threshold-based teacher view set** used by `eval/train_fuse.py` |
| [`features.py`](features.py), [`extract_features.py`](extract_features.py) | cache frozen encoder tokens per pack (`python utils/extract_features.py`) |
| [`rays.py`](rays.py) | per-patch camera rays (direction, centre, Plücker moment), ray point sampling |
| [`sampling.py`](sampling.py) | read view-aligned maps at the pixels where 3D points project |
| [`depth.py`](depth.py) | 32 log-spaced depth bins (0.25–8 m), per-patch depth histograms, expected depth |
| [`losses.py`](losses.py) | `keep_loss` (maps stay close to DINOv2) and InfoNCE |
| [`metrics.py`](metrics.py) | bits, F-score, average precision |
| [`object_eval.py`](object_eval.py) | object-level evaluation: boxes in pack coordinates, objects found, object AUC |
| [`objects.py`](objects.py) | per-frame object visibility, used by `analysis/visualize_pipeline.py` |
| [`faithful.py`](faithful.py) | data, targets and losses of the conventional VGGT / CUT3R / Point3R baselines |
| [`scene_viz.py`](scene_viz.py), [`plotting.py`](plotting.py) | helpers for qualitative figures (frames, boxes, top-down maps) |
| [`gpu.py`](gpu.py) | GPU safety for long runs: memory cap, OOM-safe calls |
