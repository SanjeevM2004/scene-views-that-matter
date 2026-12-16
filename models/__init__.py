"""Scene representation models. Every model subclasses models.base.SceneModel and is registered here.

    from models import get_model
    model = get_model("dinov2")              # or get_model("dinov2", variant="vitb14")

To add a model: write models/<name>.py with a SceneModel subclass, then add it to MODELS below.
It can then be evaluated with  python eval/evaluate.py --model <name>.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work

from models.base import SceneModel  # noqa: E402
from models.dinov2 import DinoV2, DinoV2CrossAttn  # noqa: E402
from models.geo_stream import DinoV2GeoStream  # noqa: E402
from models.vggt_mini import DinoV2VGGTMini  # noqa: E402
from models.depth_attention import DinoV2DepthAttention, DinoV2DepthDistill  # noqa: E402
from models.depth_ae import DinoV2DepthAE  # noqa: E402
from models.depth_fuse import DinoV2DepthFuse  # noqa: E402
from models.mixers import DinoV2MixCUT3R, DinoV2MixNone, DinoV2MixPoint3R, DinoV2MixVGGT  # noqa: E402

MODELS: dict[str, type[SceneModel]] = {
    # ours (paper, Sec. 3): geometry-prior attention + near-hidden BYOL pipeline        eval/train_fuse.py
    "dinov2_depth_fuse": DinoV2DepthFuse,
    # controlled mixers (paper, Claim 2): our pipeline, only the cross-view mixer swapped   eval/train_fuse.py
    "dinov2_mix_vggt": DinoV2MixVGGT,        # VGGT-style frame + global attention, O((kG)^2)
    "dinov2_mix_cut3r": DinoV2MixCUT3R,      # CUT3R-style persistent state, updated view by view
    "dinov2_mix_point3r": DinoV2MixPoint3R,  # Point3R-style 3D pointer memory
    "dinov2_mix_none": DinoV2MixNone,        # no cross-view mixing (sanity control)
    # ablation ladder (paper, Table 3, rows a-e: the history of the method)
    "dinov2": DinoV2,                        # (a) frozen DINOv2-S, views independent, no training
    "dinov2_depth_distill": DinoV2DepthDistill,  # (b) streaming slot memory + Gaussian geometry prior  eval/train_depth_attention.py
    "dinov2_vggtmini": DinoV2VGGTMini,       # (c) VGGT-style, old 100-view BYOL pipeline              eval/train_geo.py
    "dinov2_geostream": DinoV2GeoStream,     # (d) two-stream + scene memory, old pipeline, depth KL   eval/train_geo.py
    "dinov2_depth_ae": DinoV2DepthAE,        # (e) as (d), depth KL -> depth-autoencoder distillation  eval/train_geo.py
    # extras (not in the paper)
    "dinov2_depth_attention": DinoV2DepthAttention,  # (b) without depth distillation (geometry-only keys)
    "dinov2_xattn": DinoV2CrossAttn,         # training-free cross-view attention on frozen DINOv2
}


def get_model(name: str, **kwargs) -> SceneModel:
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'; registered: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
