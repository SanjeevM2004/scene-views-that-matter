# Repository guide (for contributors and coding agents)

**Read this before changing anything.** It covers how the repository is organised, the model interface, the
evaluation rules that keep all models comparable, and the coding rules. The project overview is in
[`README.md`](README.md); each folder has its own `README.md`.

---

## 1. Layout

| Folder | Holds | Rule |
|---|---|---|
| `data/` | download + room-pack scripts, `splits.json`, manifest; `raw/`, `processed/` (gitignored) | never commit data |
| `utils/` | shared, reusable functions | **any function more than one script could use goes here** |
| `models/` | scene models, one file per model, registered in `models/__init__.py` | every model subclasses `models.base.SceneModel` |
| `eval/` | training scripts and the common, model-agnostic evaluation | works for any registered model |
| `experiments/` | protocols A / B, ablations, cost, statistics, paper tables and figures | writes raw results to `results/`, plots to `experiments/plots/` |
| `analysis/` | model-free analysis (coverage, visualisations) | |
| `results/` | small versioned outputs that the paper is built from | no weights, no per-room bulk data |
| `report/`, `slides/` | paper and presentation | `report/tables/*.tex` are generated, never hand-edited |

Every runnable script puts the project root on `sys.path` and imports `from utils.<module> import ...`,
`from models import get_model`. Run scripts from the project root: `python eval/evaluate.py ...`.
There is no `scripts/` folder.

## 2. Pipeline

```
ARKitScenes video ──► room pack ──► cached tokens ──► model(k views) ──► fixed readout + probe ──► metrics
   data/               data/           utils/            models/              eval/                  results/
```

Room-pack format and the labelling rule: [`data/data.md`](data/data.md).

## 3. Model interface (`models/`)

```python
from models.base import SceneModel
from utils.room import Views     # tokens (k,D,Gh,Gw) | None, R (k,3,3) c2w, C (k,3), intr (k,4), idx (k,)

class MyModel(SceneModel):
    name = "my_model"            # registry name, results and checkpoint folder
    label = "My model"           # name shown in plots
    token_cache = None           # set a key ONLY if encode() is frozen (then tokens are cached per room)
    out_dim = 256                # channels of the output maps

    def encode(self, images): ...   # (B,3,H,W) in [0,1], upright -> (B,D,Gh,Gw)
    def forward(self, views): ...   # Views with k >= 1 -> (k, out_dim, Gh, Gw)  [or a dict with "maps" and "query"]
```

A model may use images, camera poses and intrinsics. It must **never** use the evaluation's 3D query points,
labels, meshes, or depth at test time (LiDAR depth is allowed only as a *training target* on Training rooms).
To add a model: create `models/my_model.py`, add it to `MODELS`, run `python eval/evaluate.py --model my_model`.
Nothing in `eval/` should need to change.

Conventions: frames are given to `encode` upright (rotated by `sky_direction`); `utils/features.py` rotates the
token grid back, so token (i, j) lines up with the stored pixels and intrinsics. DINOv2 loads through `torch.hub`
(`facebookresearch/dinov2`), so the first run needs internet.

## 4. Evaluation rules (keep all models comparable)

1. **Split by physical space** (`data/splits.json`): 200 Training rooms for all training and probe fitting;
   20 Validation test rooms; 15 further Validation rooms (`new`) never used during development. Never split by video.
2. **Fixed readout** (`eval/probe.py`): project x into each view, read the map there, average over the views that
   see x, append the view count and a position code. Only the small probe is fitted. So a model can change only
   what its maps contain.
3. **Probe recipe** (identical for model, control and oracle): 64 fit + 16 validation rooms from the Training split;
   dropout + weight decay; early stopping on validation loss; decision threshold tuned on validation rooms.
   Test rooms are never used for fitting or tuning.
4. **Controls**: the position-only probe B(k) (no image features) and counting O(k) (what the k views saw).
5. **Hidden-space protocols** (paper): A = first-k pool frames, all unseen surface, fill / precision / F1 + AUC
   (`experiments/frames_curve.py`); B = k random frames, 5 seeds, held-out test frames ≥ 2 s from the given ones
   with ≥ 30% overlap, AUC on what they see and the given frames did not (`experiments/fair_eval.py`).
6. **Objects** (`utils/object_eval.py`): an object is *found* if ≥ 70% of its surface is predicted occupied
   **and** ≥ 50% of the predictions within 30 cm of its box are real surface.
7. **Statistics**: per-room paired differences, bootstrap 95% CI over rooms, one-sided sign test, Holm over the
   three architectures or mixers (`experiments/paper_stats.py`). Every number in the paper is computed there; never type one by hand.

Do not change how labels, pools, probes or metrics are computed without updating this file and re-running every model.

## 5. Coding rules

- Reusable functions go in `utils/`; models in `models/`; train / test code in `eval/`; paper analyses in `experiments/`.
- Long jobs must be resumable (`--resume`, per-room caches) and run one GPU job at a time (`utils/gpu.py`, 85% VRAM cap).
- Training scripts load Training rooms only and assert it.
- Script output must be ASCII (Windows consoles use cp1252).
- ARKitScenes: `.traj` poses are world-to-camera (invert); depth PNGs are uint16 millimetres; always use `sky_direction`.
- Never commit data, room packs, raw videos, checkpoints (`*.pt`) or secrets. Keep this file and the folder
  `README.md` files in sync when the layout, data format, model interface or evaluation protocol changes.
