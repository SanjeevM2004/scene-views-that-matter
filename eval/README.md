# `eval/`: training and the common evaluation

All scripts run from the project root (`python eval/<script>.py ...`), load **Training rooms only** for training
(asserted), write weights to `checkpoints/<name>/` (gitignored), and are resumable with `--resume`.
One RTX 4060 (8 GB) is enough for every run.

## Training

| What | Command | Paper |
|---|---|---|
| 1. LiDAR depth autoencoder (`E*`, `D*`), then cache its codes z* | `python eval/train_depth_teacher.py --steps 3000` | Sec. 3.1 (A) |
| 2. **Ours** | `python eval/train_fuse.py --model dinov2_depth_fuse --steps 4500 --batch 8 --resume` | Sec. 3, Alg. 1 |
| Controlled mixers (same pipeline) | `python eval/train_fuse.py --model dinov2_mix_{vggt,cut3r,point3r} --steps 4500 --batch 8 --resume` | Claim 2 |
| Conventional VGGT / CUT3R / Point3R (own losses, no poses) | `python eval/train_faithful.py --model {vggt,cut3r,point3r} --steps 4500 --resume` | Claim 1 |
| Ablation (b) | `python eval/train_depth_attention.py --model dinov2_depth_distill --run dinov2_depth_distill --batch 8` | Table 3 |
| Ablations (c), (d), (e) | `python eval/train_geo.py --model {dinov2_vggtmini,dinov2_geostream,dinov2_depth_ae} --steps 3000 --batch 12 --resume` | Table 3 |

`train_fuse.py` implements the paper's pipeline: k ~ log-uniform in [1, 20]; 1024 balanced questions (seen /
near-hidden × occupied / free, ρ = clip(0.1 · room diagonal, 0.6, 1.5) m; data from
`utils/hidden_targets.py`); the threshold-based EMA teacher (greedy cover to 95% of the asked near-hidden voxels,
at most +32 frames); loss `L_depth + L_occ + L_BYOL + 10 L_keep`; AdamW, one-cycle LR 3e-4, bf16.
`train_geo.py` is the **old** pipeline (100-view teacher, BYOL at ray points, depth KL), kept for the ablation rows.

Long runs can be split into chunks with `--max_minutes N` (saves `model_partial.pt` and exits; rerun with `--resume`).

## Evaluation

| What | Command | Output |
|---|---|---|
| Probe + full-room metrics for k = 1..100 | `python eval/evaluate.py --model <name> --ks 1,2,3,4,5,7,10,15,20,30,40,50,70,100` | `results/performance/<name>/` |
| Conventional baselines → occupied voxels | `python eval/sota_faithful.py --model vggt_faithful --mode {firstk,random} --poses {own,true}` | `results/sota/<model>_<mode>[_truepose]/` |
| VGGT-1B released checkpoint, zero-shot (reference only) | `python eval/sota_vggt.py --ks 2,3,5,10,15,20 --width 518` | `results/sota/vggt/`, `results/performance/sota_vggt_w518/` |

**The readout is fixed for every model** ([`probe.py`](probe.py)). A 3D point x is projected into the k views, the
model's maps are read there and averaged over the views that see x, and the view count and a position code are
appended. A small MLP probe predicts P(occupied). The probe is fitted on 64 training rooms, early-stopped and
threshold-tuned on 16 more training rooms, and never fitted on test rooms. `evaluate.py` fits three probes with
the same recipe:

- **R(k)**: the model's maps (what is reported),
- **B(k)**: position and camera layout only, no image features (the *position-only control*),
- **G(k)**: oracle features from the views that saw x (a ceiling).

It also counts O(k), the share of the room the k views actually saw. Columns of `metrics.csv` are `<R|B|G|O>_<metric>`
(`ap`, `iou`, `fscore`, `unseen`, object metrics, ...). [`ladder.py`](ladder.py) (coarse-to-fine scores) and
[`object_probe.py`](object_probe.py) (object recognition) add extra columns; they are not used in the paper.

The paper's two hidden-space protocols (A: first-k frames, all unseen surface; B: random frames, held-out views,
AUC) are run from [`experiments/`](../experiments/README.md) on top of these models and probes.

## Files

| File | Purpose |
|---|---|
| `train_depth_teacher.py` | stage 1: depth autoencoder |
| `train_fuse.py` | ours + controlled mixers (final pipeline) |
| `train_faithful.py`, `sota_faithful.py` | conventional VGGT / CUT3R / Point3R: train, then predict points (aligned by one Sim(3) for own cameras) |
| `train_geo.py`, `train_depth_attention.py` | ablation-history models |
| `sota_vggt.py` | VGGT-1B zero-shot (needs `pip install git+https://github.com/facebookresearch/vggt`; weights cached in `checkpoints/hf`) |
| `evaluate.py`, `probe.py` | common evaluation and probe readout |
| `ladder.py`, `object_probe.py` | extra metrics used by `evaluate.py` |
