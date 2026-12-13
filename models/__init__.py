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
from models.fusion import DinoV2Fusion, DinoV2FusionNoHead  # noqa: E402
from models.two_stream import DinoV2TwoStream  # noqa: E402
from models.geo_stream import DinoV2GeoStream  # noqa: E402
from models.vggt_mini import DinoV2VGGTMini  # noqa: E402
from models.sota_mini import DinoV2CUT3RMini, DinoV2Point3RMini  # noqa: E402
from models.stream import DinoV2Stream  # noqa: E402
from models.depth_attention import DinoV2DepthAttention, DinoV2DepthDistill  # noqa: E402
from models.depth_ae import DinoV2DepthAE  # noqa: E402
from models.depth_fuse import DinoV2DepthFuse  # noqa: E402
from models.mixers import DinoV2MixCUT3R, DinoV2MixNone, DinoV2MixPoint3R, DinoV2MixVGGT  # noqa: E402
from models.ablations import ABLATION_MODELS  # noqa: E402

MODELS: dict[str, type[SceneModel]] = {
    "dinov2_mix_none": DinoV2MixNone,        # controlled baselines: our pipeline, cross-view mixer swapped
    "dinov2_mix_vggt": DinoV2MixVGGT,        #   VGGT global attention
    "dinov2_mix_cut3r": DinoV2MixCUT3R,      #   CUT3R recurrent state
    "dinov2_mix_point3r": DinoV2MixPoint3R,  #   Point3R 3D pointer memory
    "dinov2_depth_fuse": DinoV2DepthFuse,  # OURS: image x depth-prior fusion + near-hidden training (eval/train_fuse.py)
    "dinov2_depth_ae": DinoV2DepthAE,  # OURS: depth-AE distilled depth, depth-aggregated views (eval/train_geo.py)
    "dinov2_depth_distill": DinoV2DepthDistill,  # OURS: depth-attention streaming + sensor-depth-distilled keys
    "dinov2_depth_attention": DinoV2DepthAttention,  # geometry-only streaming fusion + adaptive teacher
    "dinov2": DinoV2,                   # frozen DINOv2 tokens per view, views independent (baseline)
    "dinov2_xattn": DinoV2CrossAttn,    # + training-free cross-view attention between views
    "dinov2_fusion": DinoV2Fusion,      # + trained view fusion (InfoNCE + keep loss), eval/train.py
    "dinov2_fusion_nohead": DinoV2FusionNoHead,   # same, room embedding = mean of maps (no head)
    "dinov2_stream": DinoV2Stream,        # OURS: streaming state (gated memory + evidence grid), eval/train_stream.py
    "dinov2_cut3rmini": DinoV2CUT3RMini,      # CUT3R-style recurrent state, trained on our data (eval/train_geo.py)
    "dinov2_point3rmini": DinoV2Point3RMini,  # Point3R-style 3D pointer memory, trained on our data (eval/train_geo.py)
    "dinov2_vggtmini": DinoV2VGGTMini,    # VGGT-style alternating attention, trained on our data (eval/train_geo.py)
    "dinov2_geostream": DinoV2GeoStream,  # two-stream + depth estimated by the model, distilled (eval/train_geo.py)
    "dinov2_twostream": DinoV2TwoStream,  # seen maps + scene memory queried at any 3D point (BYOL), eval/train_byol.py
    **ABLATION_MODELS,                    # ablations of ours (models/ablations.py), eval/train_fuse.py
}


def get_model(name: str, **kwargs) -> SceneModel:
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'; registered: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
