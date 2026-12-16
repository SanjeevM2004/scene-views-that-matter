# `models/`: scene models

Every model maps *k* posed views of a room to **one feature map per view**, aligned with that view's camera:

```
images (k,3,H,W) --encode--> tokens (k,D,14,18) --forward(views)--> maps (k,out_dim,14,18)  [+ optional query(x)]
```

A model may use images, camera poses and intrinsics. It never sees the evaluation's query points, labels, meshes
or (at test time) depth. Every model subclasses [`base.SceneModel`](base.py) and is registered by name in
[`__init__.py`](__init__.py), so any of them can be trained and evaluated by name:

```python
from models import get_model
model = get_model("dinov2_depth_fuse")   # loads checkpoints/dinov2_depth_fuse/model.pt if present
```

## Registered models and their role in the paper

| Name | File | Role | Trained by |
|---|---|---|---|
| `dinov2_depth_fuse` | [`depth_fuse.py`](depth_fuse.py) | **Ours**: image stream + distilled depth → 3D Gaussians → geometry-prior cross-view attention → scene memory → point readout | `eval/train_fuse.py` |
| `dinov2_mix_vggt` | [`mixers.py`](mixers.py) | Claim 2: our pipeline, **VGGT-style** frame + global attention mixer | `eval/train_fuse.py` |
| `dinov2_mix_cut3r` | [`mixers.py`](mixers.py) | Claim 2: our pipeline, **CUT3R-style** persistent state, view by view | `eval/train_fuse.py` |
| `dinov2_mix_point3r` | [`mixers.py`](mixers.py) | Claim 2: our pipeline, **Point3R-style** 3D pointer memory (mean merge per 20 cm voxel) | `eval/train_fuse.py` |
| `dinov2_mix_none` | [`mixers.py`](mixers.py) | sanity control: no cross-view mixing | `eval/train_fuse.py` |
| `dinov2` | [`dinov2.py`](dinov2.py) | ablation (a): frozen DINOv2-S, views independent | none |
| `dinov2_depth_distill` | [`depth_attention.py`](depth_attention.py) | ablation (b): streaming slot memory, Gaussian geometry prior on distilled depth keys | `eval/train_depth_attention.py` |
| `dinov2_vggtmini` | [`vggt_mini.py`](vggt_mini.py) | ablation (c): VGGT-style model in the old 100-view BYOL pipeline | `eval/train_geo.py` |
| `dinov2_geostream` | [`geo_stream.py`](geo_stream.py) | ablation (d): two-stream + scene memory, old pipeline, supervised depth KL | `eval/train_geo.py` |
| `dinov2_depth_ae` | [`depth_ae.py`](depth_ae.py) | ablation (e): as (d), depth KL → depth-autoencoder distillation | `eval/train_geo.py` |
| `dinov2_depth_attention` | [`depth_attention.py`](depth_attention.py) | extra: (b) without depth distillation | `eval/train_depth_attention.py` |
| `dinov2_xattn` | [`dinov2.py`](dinov2.py) | extra: training-free cross-view attention on frozen DINOv2 | none |

## Other files

| File | Content |
|---|---|
| [`depth_teacher.py`](depth_teacher.py) | the **LiDAR depth autoencoder** (`E*`, `D*`; 64-d code per patch, 32 log-depth bins). Trained by `eval/train_depth_teacher.py`, then frozen |
| [`faithful.py`](faithful.py) | Claim 1 **conventional baselines**: VGGT, CUT3R and Point3R re-implemented with their own designs and losses, no poses as input (`vggt_faithful`, `cut3r_faithful`, `point3r_faithful`). Trained by `eval/train_faithful.py`, read out by `eval/sota_faithful.py` |
| [`fusion.py`](fusion.py) | shared `Attention` / `Block` layers (it also holds an early fusion model that is no longer registered) |
| [`two_stream.py`](two_stream.py), [`stream.py`](stream.py) | base classes of `geo_stream.py` and `depth_attention.py` |

## Where the paper's architecture lives in code

`DinoV2DepthFuse` (ours) inherits `DinoV2DepthAE` → `DinoV2GeoStream` → `DinoV2TwoStream`, and overrides the cross-view mixer.

| Paper (Sec. 3.1) | Code |
|---|---|
| image stream `s_i = W t_i + φ(ray_i)` | `DinoV2DepthFuse.scene` in `depth_fuse.py`; rays from `utils/rays.py` |
| depth code `ẑ = h0(s)`, frozen `D*`, Gaussian `p_i, σ_i` | `scene` in `depth_fuse.py`, `decode` in `depth_ae.py`, autoencoder in `depth_teacher.py` |
| geometry-prior attention: two shifted 30 cm grids, `m = 16`, `ℓ = qᵀk/√d + β log P` | `GeoPriorAttention` and `DinoV2DepthFuse.mix` in `depth_fuse.py` |
| scene memory (128 latents: read, 3× self-attention, write) and refined depth | `depth_fuse.py` / `geo_stream.py` / `two_stream.py` |
| point readout: soft z-buffer weights, gated memory query, ray carving, occupancy MLP | `point_all` in `depth_ae.py`; the probe readout shared by all models is `eval/probe.py` |

To add a model: write `models/<name>.py` with a `SceneModel` subclass, add it to `MODELS`, then run
`python eval/evaluate.py --model <name>`.
