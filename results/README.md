# Results

All plots and summary tables live here, one folder per analysis. Bulky per-room data stays in `data/processed/` (gitignored).

| Folder | Produced by | Contents |
|---|---|---|
| `coverage/` | `python analysis/coverage_analysis.py` | `curves.png`: mean voxel coverage vs. number of frames (greedy / pose-FPS / uniform / random), 20 ARKitScenes Validation rooms, 10 cm voxels. `summary.csv`: per room and method, frames needed for 90/95/98/99% coverage and coverage at 25/50/100 frames. |
| `analysis/` | `python analysis/visualize_pipeline.py --vid 48018381 --frame_idx 395 --crop 3.0 --crop_on seen` | One frame (living room 48018381, 75th-percentile room by object count, frame 395; frame 572 = balcony view). `01_image_depth_mesh_voxels.png`: photo, depth, mesh, voxels. `v_wrt_v.png`: visibility judged per voxel. `o_wrt_o.png`: visibility judged per object (visible if >= 35% of its voxels are seen; `--obj_thr`), plus objects vs voxels over greedy views. `o_wrt_v.png`: voxel view with the object rule (hidden voxels of visible objects credited). Written to `<size>_octree/` by voxel size: `10_octree/` (default), `5_octree/` (`--voxel 0.05`), `20_octree/` (`--voxel 0.20`). |
| `performance/<model>/` | `python eval/evaluate.py --model <model>` | Common evaluation of a scene model, k = 0..100 views, 20 held-out Validation rooms: `<model>_performance.png` (oracle O(k), model + probe R(k), position-only control B(k); IoU, F-score, information, unseen IoU), `metrics.csv` (per room and k), `summary.json`, `split.json`, probe weights. First run: `dinov2/` (frozen DINOv2-S/14 + mean pooling). |

**Current headline (coverage):** greedy selection reaches 91% of the room at 50 frames and 97% at 100. The median number of frames for 95% is 70. Pose-only, uniform and random selection stay below 90% even at 150 frames.
