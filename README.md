# Seeing Behind the Frames

**Amortized scene completion from sparse posed views, with depth-distilled, geometry-prior attention**

Sanjeev M · Sharanya GS · Vinay C · Ashish R. Courant Institute of Mathematical Sciences, New York University

[Paper (PDF)](report/main.pdf) · [Slides](slides/presentation.pdf) · [Original proposal](report/proposal.pdf)

---

A few photos of a room show only part of it. 3D foundation models such as **VGGT**, **CUT3R** and **Point3R**
rebuild the *visible* part very well, but their training only rewards points that the given frames see.
We study **amortized completion**: from *k* posed RGB frames, build one representation that can be asked
"is this 3D point surface or empty?" anywhere in the room, **including space no frame saw**.

![Teaser: one test room from above as frames are added](experiments/plots/paper/fig_teaser.png)

*One held-out test room seen from above, with k = 2, 5 and 20 frames. The VGGT architecture trained the usual way
rebuilds only what it sees (orange = hidden surface it missed). The same architecture trained with **our pipeline**
fills the hidden surface in (green).*

## Results at a glance

We make two claims and test each one with paired statistics over held-out ARKitScenes rooms.

**Claim 1: the training pipeline matters most.** Our pipeline turns VGGT, CUT3R and Point3R from visible-only
reconstructors into completers. This holds **in every one of the 20 test rooms**, even when the conventional
models get the true cameras.

| Architecture (k = 10 frames) | Unseen-surface F1, conventional (true cams) | Unseen-surface F1, **our pipeline** | Held-out-view AUC, conventional (true cams) | Held-out-view AUC, **our pipeline** |
|---|---|---|---|---|
| VGGT    | 0.165 | **0.564** | 0.524 | **0.753** |
| CUT3R   | 0.226 | **0.558** | 0.539 | **0.746** |
| Point3R | 0.194 | **0.565** | 0.533 | **0.748** |
| Ours (pipeline + geometry-prior attention) | – | **0.566** | – | **0.748** |
| Position-only control (no image features) | – | 0.523 | – | 0.706 |

AUC chance level is 0.5. Paired gain at k = 10: **+0.33 to +0.40 F1** and **+0.19 to +0.22 AUC**, 20/20 rooms,
sign-test p = 2⁻²⁰ (and 15/15 on rooms never used during development).

![Claim 1](experiments/plots/paper/fig_claim1.png)

**Claim 2: geometry-prior attention is the best mixer inside that pipeline.** With data, losses and readout
fixed, it fills the most hidden surface at every k (+0.025 to +0.027 fill vs. the VGGT and CUT3R mixers).
It beats the CUT3R mixer on F1 in 16/20 rooms (p = 0.006). Its cost is **linear in k**, and from about 70
frames on it is the fastest mixer (1.2×, 1.8× and 3.8× faster than the VGGT, CUT3R and Point3R mixers at
k = 100). It does **not** rank held-out views better: AUC is tied. See the [paper](report/main.pdf), Table 2.

![Claim 2](experiments/plots/paper/fig_claim2.png)

All models are trained on **200 rooms (4.4% of ARKitScenes training videos) on a single 8 GB GPU**.

## Architecture

![Architecture](report/figures/architecture.png)

The model sees **only posed RGB frames** at test time. LiDAR depth is used **only during training**.

**(A) Depth autoencoder (training only).** A small transformer encodes LiDAR depth into a 64-d code `z*` per
image patch. A decoder `D*` turns a code back into a distribution over 32 depth bins (0.25 to 8 m). After
training, both are frozen. The code is an almost lossless target (abs-rel 0.018).

**(B) Scene representation (test time).**
1. **Image stream.** Frozen DINOv2-S gives 14 × 18 patch tokens per frame. Each token gets a code of its camera
   ray: `s_i = W t_i + φ(ray_i)`.
2. **Depth from RGB.** A head predicts a depth code `ẑ_i` and the *shared frozen* `D*` decodes it. So each patch
   becomes a 3D point `p_i` with an uncertainty `σ_i` (a 3D Gaussian).
3. **Geometry-prior cross-view attention.** A patch attends only to patches of *other* views that fall in the
   same 30 cm cell (two shifted grids, at most 16 neighbours each). The logit is

   `ℓ_ij = q_iᵀ k_j / √d + β · log P(i and j are the same 3D place)`

   `P` is the exact overlap of the two Gaussians, so the attention trusts image similarity only where the
   geometry allows a match. With β = 0 it is plain attention: the prior can be ignored but never forced.
   Cost is O(k·G·m) instead of O((k·G)²) for global attention.
4. **Scene memory.** 128 learned latents read all patches (image + geometry code), think with 3 self-attention
   blocks, and write context back to each patch, as in Perceiver. A refined depth code is decoded by the same `D*`.
5. **Point readout.** A query point `x` is projected into every view. Its features are weighted by how likely `x`
   is the visible surface there (a soft z-buffer from the predicted depth), plus a gated memory query and ray-carving
   evidence. An MLP gives `p(occupied | x)`.

**(C) Training pipeline (training only).** The key idea is to *ask only questions that can be answered*:
- **Near-hidden questions.** We ask about seen voxels and about unseen voxels within a radius ρ of the seen
  surface. Far-hidden voxels are never asked, because the frames carry no information about them.
- **Threshold-based BYOL teacher.** An EMA copy of the model sees the student's frames *plus* frames chosen greedily
  until 95% of the asked near-hidden voxels are observed. So the teacher always sees the answer.
- **Loss:** `L = L_depth (code distillation) + L_occ (BCE) + L_BYOL + 10 · L_keep`.

The full method, the two propositions behind it, and the ablation history are in the [paper](report/main.pdf).

## Repository map

| Folder | What is in it | Guide |
|---|---|---|
| [`data/`](data/) | download ARKitScenes, build room packs, room splits | [`data/README.md`](data/README.md), **details in [`data/data.md`](data/data.md)** |
| [`utils/`](utils/) | shared code: readers, geometry, voxels, view selection, datasets, metrics | [`utils/README.md`](utils/README.md) |
| [`models/`](models/) | our model, the controlled mixers, the re-implemented VGGT / CUT3R / Point3R, ablation models | [`models/README.md`](models/README.md) |
| [`eval/`](eval/) | training scripts and the common evaluation (probe readout) | [`eval/README.md`](eval/README.md) |
| [`experiments/`](experiments/) | every paper number, table and figure, plus extra analyses | [`experiments/README.md`](experiments/README.md) |
| [`analysis/`](analysis/) | model-free analysis: frame coverage, pipeline visualisations | [`analysis/README.md`](analysis/README.md) |
| [`results/`](results/) | saved outputs (JSON / CSV / plots) that the figures and tables are built from | [`results/README.md`](results/README.md) |
| [`report/`](report/) | the paper (LaTeX source, figures, tables, PDF) and the proposal | [`report/README.md`](report/README.md) |
| [`slides/`](slides/) | the presentation | [`slides/README.md`](slides/README.md) |

Contributor and coding-agent rules (model interface, data format, no-leakage rules): [`AGENTS.md`](AGENTS.md).

## Quick start

```bash
# 1. environment (install the PyTorch build for your CUDA first)
pip install -r requirements.txt

# 2. data: the exact 200 + 20 + 15 rooms of the paper (see data/data.md)
python data/prepare_paper_data.py --delete_raw          # download + pack; resumable

# 3. train (stage 1: depth autoencoder; stage 2: our model)
python eval/train_depth_teacher.py --steps 3000
python eval/train_fuse.py --model dinov2_depth_fuse --steps 4500 --batch 8 --resume

# 4. evaluate: fit the probe and score k = 1..100 views on the 20 test rooms
python eval/evaluate.py --model dinov2_depth_fuse

# 5. paper numbers, tables and figures from the saved results
python experiments/paper_stats.py && python experiments/paper_tables.py && python experiments/paper_figures.py
```

Step 5 needs only the files in `results/`, so the tables and figures can be rebuilt without data or GPU.
Each run of steps 3 and 4 fits on one 8 GB GPU. All long jobs are resumable (`--resume`).
The full reproduction order, including the baselines, is in [`experiments/README.md`](experiments/README.md#reproduce-the-paper).

## Citation

```bibtex
@misc{m2026seeing,
  title  = {Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views
            with Depth-Distilled, Geometry-Prior Attention},
  author = {M, Sanjeev and GS, Sharanya and C, Vinay and R, Ashish},
  year   = {2026},
  note   = {Courant Institute of Mathematical Sciences, New York University}
}
```

## License

Code: see [`LICENSE`](LICENSE). ARKitScenes data is under Apple's own license; it is **not** included here and
must be downloaded from Apple (see [`data/data.md`](data/data.md)).
