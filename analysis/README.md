# `analysis/`: model-free analysis

These scripts need data but no trained model.

| Script | What it shows | Output |
|---|---|---|
| [`coverage_analysis.py`](coverage_analysis.py) | How many frames are needed to see a room. Mesh voxels (10 cm) are projected into every frame with a depth occlusion test, giving a frame × voxel incidence matrix. Then lazy greedy max-coverage is compared with pose farthest-point sampling, uniform and random selection. This justifies the 100-frame pool (97% coverage) and gives the geometric k₉₅ = 70. | `results/coverage/curves.png` (paper, Appendix C), `summary.csv` |
| [`visualize_pipeline.py`](visualize_pipeline.py) | One frame walked through the label pipeline: photo → depth → mesh → voxels, and which voxels / objects count as seen | `results/analysis/10_octree/` |
| [`view_depth.py`](view_depth.py) | One raw ARKitScenes frame: RGB next to coloured depth, rotated upright | a window, or a PNG with `--out` |

```bash
python analysis/coverage_analysis.py                    # all downloaded Validation videos
python analysis/visualize_pipeline.py --vid 48018381 --frame_idx 395 --crop 3.0 --crop_on seen
python analysis/view_depth.py 42446535 --frame 179
```

Coverage results: greedy selection reaches 91% of the room at 50 frames and 97% at 100. The median room needs 70
frames for 95%. Pose-only, uniform and random selection stay below 90% even at 150 frames.
