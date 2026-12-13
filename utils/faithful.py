"""Data, ground truth and losses for the paper-faithful baselines (models/faithful.py, eval/train_faithful.py).

Ground truth per frame set S (in the order given; frame 1 = S[0] = world):
  depth  sensor depth resized to 56 x 72 (nearest, 0 = invalid)
  self   camera-frame point map (depth * ray);  world  point map in frame-1 coordinates
  pose   c2w relative to frame 1 (quaternion, centre) and VGGT's w2c encoding (quaternion, translation, FoV)
Training rooms only (asserted by the caller); test rooms are only used for prediction (no depth read).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from utils.arkit import LOWRES_HW

OH, OW = 56, 72
ALPHA = 0.2          # confidence regulariser (DUSt3R / MASt3R value; the papers do not state theirs)


def frame_times(names) -> np.ndarray:
    """'40753679_6790.315.png' -> 6790.315 (capture time, s)."""
    return np.array([float(Path(n).stem.split("_")[1]) for n in names])


def depth_small(pack: Path) -> np.ndarray:
    """(100, 56, 72) uint16 mm, cached as <pack>/depth_56x72.npy."""
    f = pack / "depth_56x72.npy"
    if f.exists():
        return np.load(f)
    import cv2
    names = np.load(pack / "pack.npz")["names"]
    d = np.stack([cv2.resize(cv2.imread(str(pack / "depth" / n), -1), (OW, OH), interpolation=cv2.INTER_NEAREST)
                  for n in names])
    np.save(f, d)
    return d


class Rooms:
    """Per pack: cameras, capture times, small depth (training only), tokens (memory-mapped)."""

    def __init__(self, packs, depth: bool = True):
        self.packs = list(packs)
        self.cam, self.depth, self.tok, self.times, self.n_frames = [], [], [], [], []
        for p in self.packs:
            z = np.load(p / "pack.npz")
            self.cam.append((z["R_c2w"].astype(np.float32), z["C"].astype(np.float32), z["intr"].astype(np.float32)))
            self.times.append(frame_times(z["names"]))
            self.n_frames.append(len(z["names"]))
            self.tok.append(np.load(p / "feats_dinov2_vits14.npy", mmap_mode="r"))
            if depth:
                assert json.loads((p / "meta.json").read_text())["split"] == "Training", "depth of a test room"
                depth_small(p)                                         # make sure the cache exists
                self.depth.append(np.load(p / "depth_56x72.npy", mmap_mode="r"))   # read from disk on demand

    def time_order(self, n: int, S) -> np.ndarray:
        S = np.asarray(S)
        return S[np.argsort(self.times[n][S], kind="stable")]

    def item(self, n: int, S, device="cuda") -> dict:
        S = np.asarray(S)
        R, C, intr = self.cam[n]
        out = {"tokens": torch.from_numpy(np.ascontiguousarray(self.tok[n][S])).to(device),
               "R": torch.from_numpy(R[S]).to(device), "C": torch.from_numpy(C[S]).to(device),
               "intr": torch.from_numpy(intr[S]).to(device)}
        if self.depth:
            out["depth"] = torch.from_numpy(self.depth[n][S].astype(np.float32) / 1000).to(device)
        return out


def collate(items: list[dict]) -> dict:
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


# ------------------------------------------------------------------ geometry
def rot_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 4) [x, y, z, w], w >= 0."""
    m = R.float()
    w = torch.sqrt((1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]).clamp(min=1e-8)) / 2
    x = torch.sqrt((1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp(min=1e-8)) / 2
    y = torch.sqrt((1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]).clamp(min=1e-8)) / 2
    z = torch.sqrt((1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]).clamp(min=1e-8)) / 2
    x = x * torch.sign(m[..., 2, 1] - m[..., 1, 2] + 1e-12)
    y = y * torch.sign(m[..., 0, 2] - m[..., 2, 0] + 1e-12)
    z = z * torch.sign(m[..., 1, 0] - m[..., 0, 1] + 1e-12)
    q = F.normalize(torch.stack([x, y, z, w], -1), dim=-1)
    return q * torch.where(q[..., 3:] < 0, -1.0, 1.0)


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = F.normalize(q.float(), dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def pixel_dirs(intr: torch.Tensor) -> torch.Tensor:
    """intr (..., 4) at 192 x 256 -> camera-frame ray (z = 1) per output pixel (..., 3, 56, 72)."""
    H, W = LOWRES_HW
    dev = intr.device
    v = (torch.arange(OH, device=dev) + 0.5) * H / OH - 0.5
    u = (torch.arange(OW, device=dev) + 0.5) * W / OW - 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    fx, fy, cx, cy = (intr[..., i, None, None] for i in range(4))
    return torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like((uu - cx) / fx)], -3)


def fov_of(intr: torch.Tensor) -> torch.Tensor:
    H, W = LOWRES_HW
    return torch.stack([2 * torch.atan(H / (2 * intr[..., 1])), 2 * torch.atan(W / (2 * intr[..., 0]))], -1)


def intr_from_fov(fov: torch.Tensor) -> torch.Tensor:
    """Principal point at the centre (as VGGT assumes)."""
    H, W = LOWRES_HW
    fy = H / (2 * torch.tan(fov[..., 0].clamp(0.2, 3.0) / 2))
    fx = W / (2 * torch.tan(fov[..., 1].clamp(0.2, 3.0) / 2))
    return torch.stack([fx, fy, torch.full_like(fx, (W - 1) / 2), torch.full_like(fx, (H - 1) / 2)], -1)


def ground_truth(b: dict) -> dict:
    """Batched GT (B, k, ...) in frame-1 coordinates."""
    R, C, intr, D = b["R"], b["C"], b["intr"], b["depth"]
    R1, C1 = R[:, :1], C[:, :1]
    Rr = R1.transpose(-1, -2) @ R                                              # c2w relative to frame 1
    Cr = torch.einsum("bkji,bkj->bki", R1.expand_as(R), C - C1)                # R1^T (C - C1)
    selfp = pixel_dirs(intr) * D[:, :, None]                                   # (B, k, 3, H, W)
    world = torch.einsum("bkij,bkjhw->bkihw", Rr, selfp) + Cr[..., None, None]
    valid = D > 0
    s = (world.norm(dim=2) * valid).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp(min=1)   # mean distance
    Rw = Rr.transpose(-1, -2)                                                  # w2c (VGGT's encoding)
    tw = -torch.einsum("bkij,bkj->bki", Rw, Cr)
    return {"self": selfp, "world": world, "depth": D, "valid": valid, "scale": s.clamp(min=1e-3),
            "q_c2w": rot_to_quat(Rr), "C": Cr, "q_w2c": rot_to_quat(Rw), "t_w2c": tw, "fov": fov_of(intr),
            "Rr": Rr}


def raymaps(gt: dict, intr: torch.Tensor) -> torch.Tensor:
    """CUT3R raymap per PATCH (B, k, 252, 9): [d, c, c x d] in frame-1 coordinates (metric)."""
    d = pixel_dirs(intr)                                                        # (B, k, 3, 56, 72)
    d = F.avg_pool2d(d.flatten(0, 1), 4).view(*d.shape[:3], 14, 18)
    d = F.normalize(torch.einsum("bkij,bkjhw->bkihw", gt["Rr"], d), dim=2).flatten(3).transpose(2, 3)
    c = gt["C"][:, :, None].expand_as(d)
    return torch.cat([d, c, torch.cross(c, d, dim=-1)], -1)


# ------------------------------------------------------------------ losses
def conf_reg(pred, gt, conf, valid, grad: bool):
    """sum c ||x^ - x|| - a log c  (+ VGGT's gradient term c ||grad x^ - grad x||); pred/gt (N, C, H, W)."""
    err = (pred.float() - gt).norm(dim=1)
    loss = (conf * err - ALPHA * conf.log())[valid].mean()
    if grad:
        for dim in (2, 3):
            dp, dg = pred.float().diff(dim=dim), gt.diff(dim=dim)
            sl = [slice(None)] * 3
            sl[dim - 1] = slice(1, None)
            v = valid[tuple(sl)] & valid[tuple(s if i != dim - 1 else slice(None, -1) for i, s in enumerate(sl))]
            c = conf[tuple(sl)]
            loss = loss + (c * (dp - dg).norm(dim=1))[v].mean()
    return loss


def vggt_loss(out: dict, gt: dict) -> dict:
    s = gt["scale"][:, None]
    g_hat = torch.cat([out["q"], out["t"], out["fov"]], -1)
    g = torch.cat([gt["q_w2c"], gt["t_w2c"] / s[..., None], gt["fov"]], -1)
    cam = F.huber_loss(g_hat, g, reduction="none").sum(-1).mean()
    v = gt["valid"].flatten(0, 1)
    dep = conf_reg(out["depth"].flatten(0, 1)[:, None], (gt["depth"] / s[..., None, None]).flatten(0, 1)[:, None],
                   out["dconf"].flatten(0, 1), v, grad=True)
    pm = conf_reg(out["pts"].flatten(0, 1), (gt["world"] / s[..., None, None, None]).flatten(0, 1),
                  out["pconf"].flatten(0, 1), v, grad=True)
    return {"loss": cam + dep + pm, "cam": cam, "depth": dep, "pmap": pm}


def stream_loss(out: dict, gt: dict) -> dict:
    """CUT3R / Point3R: confidence-aware regression of both point maps (metric: s^ = s) + pose loss."""
    s = gt["scale"][:, None]
    v = gt["valid"].flatten(0, 1)
    ss = s[..., None, None, None]
    lp = sum(conf_reg((out[key] / ss).flatten(0, 1), (gt[key] / ss).flatten(0, 1),
                      out[ckey].flatten(0, 1), v, grad=False) for key, ckey in (("self", "sconf"), ("world", "wconf")))
    pose = ((out["q"] - gt["q_c2w"]).norm(dim=-1) + ((out["t"] - gt["C"]) / s[..., None]).norm(dim=-1)).mean()
    return {"loss": lp + pose, "pmap": lp, "pose": pose}


# ------------------------------------------------------------------ prediction -> world points (eval)
@torch.no_grad()
def predict_points(model, rooms: Rooms, n: int, S, device="cuda"):
    """Given frames S of room n -> predicted points (N, 3), confidence (N,), cameras R (k,3,3), C (k,3) in the
    model's frame-1 world, plus the frame order used (time order for the streaming models)."""
    name = model.name
    S = rooms.time_order(n, S) if name != "vggt_faithful" else np.asarray(S)
    b = rooms.item(n, S, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if name == "point3r_faithful":
            out = model(b["tokens"][None], fuse=True)
        else:
            out = model(b["tokens"][None])
    if name == "vggt_faithful":                                   # depth + cameras (as in the paper's eval)
        Rw = quat_to_rot(out["q"][0])
        Rc = Rw.transpose(-1, -2)
        Cc = -torch.einsum("kij,kj->ki", Rc, out["t"][0])
        selfp = pixel_dirs(intr_from_fov(out["fov"][0])) * out["depth"][0][:, None]
        pts = torch.einsum("kij,kjhw->kihw", Rc, selfp) + Cc[..., None, None]
        conf = out["dconf"][0]
        cam = pixel_dirs(b["intr"]) * out["depth"][0][:, None]    # camera-frame points with the true intrinsics
        cconf = conf
    else:
        Rc, Cc = quat_to_rot(out["q"][0]), out["t"][0]
        pts, conf = out["world"][0], out["wconf"][0]
        cam, cconf = out["self"][0], out["sconf"][0]
    flat = lambda t: t.permute(0, 2, 3, 1).float().cpu().numpy()               # (k, H, W, 3)
    return {"pts": flat(pts).reshape(-1, 3), "conf": conf.reshape(-1).float().cpu().numpy(),
            "R": Rc.float().cpu().numpy(), "C": Cc.float().cpu().numpy(), "order": S,
            "cam": flat(cam), "cconf": cconf.float().cpu().numpy()}
