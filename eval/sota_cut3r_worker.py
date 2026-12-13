#!/usr/bin/env python3
"""CUT3R worker: one streaming pass over each room's 100 pool frames, cache per-view predictions.

Runs ONLY CUT3R's own code (third_party/CUT3R), in its own process: CUT3R's bundled CroCo imports a
top-level `models` package that would clash with ours. The scorer is eval/sota_cut3r.py.

CUT3R (Wang et al., CVPR 2025) is causal: view i's output depends only on views 1..i (a recurrent scene
state). So one pass gives the reconstruction for EVERY k: the union of the first k views' points.
Test-time input: RGB frames only (upright). No poses, intrinsics or depth.

Safety: the checkpoint (3.2 GB pickle) is loaded with torch.load(weights_only=True), allowlisting only
omegaconf config containers; the model config string is parsed with a literal-only evaluator instead of
CUT3R's own eval(). Weights: checkpoints/cut3r/cut3r_512_dpt_4_64.pth (the authors' final checkpoint).

Cache per room: results/sota/cut3r/<video_id>.npz
  pts (P, h, w, 3) float16  points in CUT3R's world frame (view-i points from views 1..i), stride 4
  conf (P, h, w) float16, c2w (P, 4, 4) float32 predicted cameras, rot (rot90 count used for upright)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (HERE, ROOT)]
CUT = ROOT / "third_party" / "CUT3R"
sys.path.insert(0, str(CUT / "src"))
sys.path.insert(0, str(CUT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROT_K = {"Up": 0, "Left": 3, "Right": 1, "Down": 2}   # same as utils/arkit.py
STRIDE = 4


def safe_load(path: Path) -> dict:
    import importlib
    import re
    import typing
    import collections
    from omegaconf import DictConfig, ListConfig, nodes
    from omegaconf.base import ContainerMetadata, Metadata
    allowed = [DictConfig, ListConfig, ContainerMetadata, Metadata, typing.Any, dict, list, int, float, str, bool,
               collections.defaultdict] + [getattr(nodes, n) for n in dir(nodes) if n.endswith("Node")]
    for _ in range(10):
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:  # allowlist further omegaconf/typing containers only
            m = re.search(r"Unsupported global: GLOBAL ([\w\.]+)", str(e))
            if not m or not m.group(1).startswith(("omegaconf", "typing", "builtins", "collections")):
                raise
            mod, _, name = m.group(1).rpartition(".")
            allowed.append(getattr(importlib.import_module(mod), name))
    raise RuntimeError("could not load checkpoint safely")


def _literal(node):
    """Literal-only evaluator: numbers, strings, tuples, lists, True/False/None, inf, -x."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_literal(e) for e in node.elts]
        return tuple(vals) if isinstance(node, ast.Tuple) else vals
    if isinstance(node, ast.Name) and node.id in ("inf", "True", "False", "None"):
        return {"inf": float("inf"), "True": True, "False": False, "None": None}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    raise ValueError(f"non-literal in model config: {ast.dump(node)[:80]}")


def build_model(ck: dict):
    from dust3r.model import ARCroco3DStereo, ARCroco3DStereoConfig
    s = str(ck["args"]["model"])
    s = s.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")          # as in CUT3R's load_model
    tree = ast.parse(s, mode="eval").body
    assert isinstance(tree, ast.Call) and tree.func.id == "ARCroco3DStereo", "unexpected config structure"
    inner = tree.args[0]
    assert isinstance(inner, ast.Call) and inner.func.id == "ARCroco3DStereoConfig", "unexpected config structure"
    kw = {k.arg: _literal(k.value) for k in inner.keywords}
    kw["landscape_only"] = False                                      # as in CUT3R's load_model
    net = ARCroco3DStereo(ARCroco3DStereoConfig(**kw))
    print("load_state_dict:", net.load_state_dict(ck["model"], strict=False), flush=True)
    return net


def room_views(pack: Path, tmp: Path, size: int):
    from dust3r.utils.image import load_images
    meta = json.loads((pack / "meta.json").read_text())
    k = ROT_K.get(meta.get("sky_direction", "Up"), 0)
    names = np.load(pack / "pack.npz")["names"]
    paths = []
    for i, n in enumerate(names):
        img = np.rot90(np.asarray(Image.open(pack / "rgb" / str(n)).convert("RGB")), k)
        p = tmp / f"{i:03d}.png"
        Image.fromarray(np.ascontiguousarray(img)).save(p)
        paths.append(str(p))
    images = load_images(paths, size=size, verbose=False)
    views = []
    for i, im in enumerate(images):
        views.append({"img": im["img"], "ray_map": torch.full((im["img"].shape[0], 6, *im["img"].shape[-2:]), torch.nan),
                      "true_shape": torch.from_numpy(im["true_shape"]), "idx": i, "instance": str(i),
                      "camera_pose": torch.eye(4).unsqueeze(0), "img_mask": torch.tensor(True).unsqueeze(0),
                      "ray_mask": torch.tensor(False).unsqueeze(0), "update": torch.tensor(True).unsqueeze(0),
                      "reset": torch.tensor(False).unsqueeze(0)})
    return views, k


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--packs", nargs="+", required=True)
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "cut3r" / "cut3r_512_dpt_4_64.pth"))
    p.add_argument("--out", default=str(ROOT / "results" / "sota" / "cut3r"))
    p.add_argument("--size", type=int, default=512)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [Path(q) for q in args.packs if not (out / f"{Path(q).name}.npz").exists()]
    if not todo:
        print("all cached", flush=True)
        return 0
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.cuda.set_per_process_memory_fraction(0.85)
    from dust3r.inference import inference_recurrent   # true streaming: one view at a time into the state
    from dust3r.utils.camera import pose_encoding_to_camera
    model = build_model(safe_load(Path(args.ckpt))).cuda().eval()
    for pack in todo:
        with tempfile.TemporaryDirectory() as tmp:
            views, rot = room_views(pack, Path(tmp), args.size)
            with torch.no_grad():
                outputs, _ = inference_recurrent(views, model, "cuda", verbose=False)
        pts, conf, c2w = [], [], []
        for pred in outputs["pred"]:
            pose = pose_encoding_to_camera(pred["camera_pose"].clone()).cpu()[0]      # (4, 4) c2w
            ps = pred["pts3d_in_self_view"].cpu()[0]                                  # (H, W, 3) camera frame
            pw = ps @ pose[:3, :3].T + pose[:3, 3]
            pts.append(pw[::STRIDE, ::STRIDE].numpy().astype(np.float16))
            conf.append(pred["conf_self"].cpu()[0][::STRIDE, ::STRIDE].numpy().astype(np.float16))
            c2w.append(pose.numpy().astype(np.float32))
        np.savez_compressed(out / f"{pack.name}.npz", pts=np.stack(pts), conf=np.stack(conf), c2w=np.stack(c2w), rot=rot)
        del outputs, views
        torch.cuda.empty_cache()
        print(f"cached {pack.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
