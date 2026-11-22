# Sparse-to-Dense Video Latent Prediction (JEPA-style prototype)

This is **new experimental code**, NOT the official implementation of V-JEPA or FrameOracle.

- Teacher: frozen `facebook/dinov2-base`, 16 frame CLS vectors, `[B,16,768]`.
- Student: same pretrained image backbone on K selected frames, plus a **trainable temporal transformer and learned temporal query predictor**, `[B,K,768] -> [B,16,768]`.
- Default: freeze the student image backbone as well, train just the temporal student and predictor. Use `--train-student-backbone` to fine-tune a separate student image backbone.
- Loss: normalized feature regression + cosine feature loss on **unobserved** time positions; optional seen-position loss.
- WFS-SB selector: optional preprocessing script generates indices for K=4/6/8 from a 16-frame pool with CLIP scores and the official WFS-SB `wfs/core.py`.

## 1. Clone the research repositories

```bash
mkdir sparse-video && cd sparse-video
git clone https://github.com/MAC-AutoML/WFS-SB.git
git clone https://github.com/facebookresearch/vjepa2.git
# Extract sparse_jepa_starter.zip alongside the two repositories.
```

The V-JEPA repository is **for studying or later reusing its full video architecture**. This starter does not import V-JEPA weights or code; it implements a standalone JEPA-style latent predictor. Likewise FrameOracle does not have a verified downloadable selector checkpoint in this setup.

## 2. Environment (Linux recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install torch/torchvision appropriate for your NVIDIA driver and CUDA version:
# https://pytorch.org/get-started/locally/
python -m pip install -r sparse_jepa_starter/requirements.txt
cd sparse_jepa_starter
python smoke.py
```

For full WFS original preprocessing and LVLM evaluation, follow `WFS-SB/README.md` in a dedicated environment. Its `lmms-eval` patch and heavy dependencies are **not needed** for these starter scripts.

## 3. Dataset

Place video clips in `../videos/` (e.g. `../videos/clip1.mp4`). Clips with duplicate stems in different subdirectories should be renamed uniquely. The loader uses 16 uniformly spaced video frames, with stable integer indices 0..15. This slow random-access video decoder is for debugging, not production throughput.

To run the original 16->K selection without WFS:

```bash
python train.py --videos ../videos --k 4 --max-videos 20 --epochs 1 --batch-size 1
```

By default, this uses uniform K-frame selection. Verify the model downloads from Hugging Face on your first run.

## 4. WFS-SB for K=4/6/8 (16 candidate frames)

For each video stem, supply one natural-language query in `queries.json`:

```json
{
  "clip1": "What action happens first?",
  "clip2": "What changes in the scene?"
}
```

Then:

```bash
python make_wfs_indices.py \
  --videos ../videos \
  --queries queries.json \
  --wfs-repo ../WFS-SB \
  --output selections.json \
  --max-videos 20

for K in 4 6 8; do
  python train.py --videos ../videos --k "$K" \
    --selection-json selections.json --max-videos 20 \
    --epochs 3 --batch-size 1 --output "checkpoints/wfs_k${K}.pt"
done
```

**Important:** This protocol applies WFS to **only 16 candidate relevance scores**, which is a deliberately altered setting relative to the paper's original dense sampling (often around 1 FPS). With just 16 scores, wavelet boundaries can be unstable and the method may revert to its uniform-plus-top-score fallback. The selector's public implementation selects from more densely sampled frames in its own long-video experiments. Do not report these results as a faithful reproduction of the paper's long-video benchmark numbers.

In the optional WFS preprocessing script, CLIP supplies relevance scores, rather than the paper's default BLIP-2; this is a speed-friendly prototype choice, not a faithful BLIP-2 reproduction.

## 5. Full student fine-tuning

```bash
python train.py --videos ../videos --k 4 --selection-json selections.json \
  --train-student-backbone --batch-size 1 --chunk-size 2 --epochs 3
```

This loads TWO separate DINOv2-base backbones: one frozen teacher, one trainable student. GPU memory and runtime will be considerably higher. For datasets bigger than a smoke test, use cached video decoding/features, batching, validation splits, and mixed precision.

## 6. Shapes, objective and checkpoints

```text
video [B,16,3,224,224]
  ├── frozen DINOv2 teacher  ──────────> target Z_T [B,16,768]
  └── choose K frames (K=4/6/8)
       └── student image backbone ─────> observed Z_S [B,K,768]
            └── temporal Transformer ─> context [B,K,768]
                 └── learned 16 queries + cross-attention
                      └── predicted target Z_hat [B,16,768]
```

Regression loss is computed on **missing teacher positions** (`16-K` frames), with optional extra seen-frame loss using `--context-weight`. This is JEPA-*style*: latent prediction with visible contexts, target positions and a frozen target encoder. It does not reproduce the full native V-JEPA 2 spatiotemporal tokenization, masking, or pretrained video weights.

The saved `.pt` checkpoint contains the temporal predictor and, when enabled, the separately trainable student DINOv2 parameters.

## Limitations

- No validation metric, checkpoint selection, downstream probes, or distributed training yet.
- This model predicts per-frame DINOv2 CLS tokens, **not** full spatial patch tokens or V-JEPA tubelet tokens.
- WFS is query-conditioned; choose queries at inference time if using this selector.
- Exact absent events cannot necessarily be recovered from K frames. Evaluate downstream faithfulness separately from matching teacher latents.
