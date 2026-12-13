"""PAPER-FAITHFUL re-implementations of VGGT, CUT3R and Point3R, trained on our rooms with THEIR losses.

Unlike models/vggt_mini.py and models/sota_mini.py (their attention, OUR losses), these follow each paper's
design and training objective. None of our ideas are used: no occupancy loss, no BYOL/EMA teacher, no
100-view teacher, no depth autoencoder, no scene-memory query, and NO camera poses as input. Input = the k
given frames only (frozen DINOv2-S tokens, 14 x 18 patches); every model predicts its own cameras.

  VGGT    (Wang et al., CVPR 2025)  per frame: camera token + 4 register tokens (frame 1 has its own set) +
          patch tokens; L x [frame attention, global attention]; camera head = 4 self-attention layers on the
          camera tokens + linear -> g = [quaternion, translation, field of view] (frame 1 = world);
          DPT-like head on multi-level tokens -> depth + confidence, point map (frame-1 coords) + confidence.
          Loss: Huber(g) + sum ||S*(D^-D)|| + ||S*(grad D^-grad D)|| - a log S (same for the point map).
          GT normalised by the mean distance of the frame-1 point map to the origin. (Tracking: no GT, dropped.)
  CUT3R   (Wang et al., CVPR 2025)  persistent state of learnable tokens; per frame (in time order) a pose
          token + image tokens and the state go through two intertwined decoders (each attends to the other),
          the state output replaces the state. Heads: self-frame point map + conf (DPT-like), world point map +
          conf from pose-token-modulated tokens (2 blocks), pose MLP -> [quaternion, translation] (c2w, frame-1
          world). Raymap query: with p = 0.2 a frame (not the first) is replaced by its raymap; it reads the
          state but does not update it. Loss: sum c ||x^/s - x/s|| - a log c  (both point maps; metric, s^ = s)
          + ||q^ - q|| + ||t^/s - t/s||.
  Point3R (Wu et al., 2025)  explicit pointer memory: 3D positions + features. Frame 0 interacts with an
          embedding of its own tokens; afterwards image tokens (positions = patch means of the PREVIOUS frame's
          global point map) and pointers (their 3D positions) attend to each other with a 3D hierarchical RoPE
          (4 bases, averaged). New pointers: patch means of the global point map, features MLP(F, F') + geometry
          encoder. Fusion: nearest pointer closer than delta = |bbox / 20| is replaced by the mean of its new
          neighbours (Eq. 10 as written), else appended. Pose token from a small pose memory. Heads and loss as
          CUT3R. Curriculum: 5 frames without fusion, then 8 frames with fusion.

Stated simplifications (same for all three): frozen DINOv2-S tokens (+2 trainable frame blocks for CUT3R /
Point3R, whose encoders are trained) instead of ViT-L; width 256; outputs at 56 x 72 (4 x the patch grid);
200 ARKit rooms; no colour augmentation (tokens are cached); 2D positions = learned embedding.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import Block
from models.two_stream import point_code

GH, GW = 14, 18
UP = 4
OH, OW = GH * UP, GW * UP
FEAT = 384


# ------------------------------------------------------------------ shared pieces
def rope3d(t: torch.Tensor, pos: torch.Tensor | None, bases=(10.0, 100.0, 1000.0, 10000.0)) -> torch.Tensor:
    """Point3R's 3D hierarchical RoPE: t (B, h, N, dh), pos (B, N, 3) metres; rotations with 4 bases, averaged."""
    if pos is None:
        return t
    dh = t.shape[-1]
    na = (dh // 6) * 2
    nf = na // 2
    out = 0
    tf = t.float()
    for b in bases:
        freq = b ** (-torch.arange(nf, device=t.device, dtype=torch.float32) / nf)
        parts = []
        for a in range(3):
            seg = tf[..., a * na:(a + 1) * na]
            ang = pos[:, None, :, a, None].float() * freq
            c, s = ang.cos(), ang.sin()
            x1, x2 = seg[..., 0::2], seg[..., 1::2]
            parts.append(torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2))
        parts.append(tf[..., 3 * na:])
        out = out + torch.cat(parts, -1)
    return (out / len(bases)).to(t.dtype)


class RAttn(nn.Module):
    def __init__(self, w: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(w, w) for _ in range(4))

    def forward(self, x, kv, px=None, pk=None):
        B, N, w = x.shape
        M, h = kv.shape[1], self.h
        Q = rope3d(self.q(x).view(B, N, h, -1).transpose(1, 2), px)
        K = rope3d(self.k(kv).view(B, M, h, -1).transpose(1, 2), pk)
        V = self.v(kv).view(B, M, h, -1).transpose(1, 2)
        o = F.scaled_dot_product_attention(Q, K.to(Q.dtype), V.to(Q.dtype))
        return self.o(o.transpose(1, 2).reshape(B, N, w))


class DecBlock(nn.Module):
    """CroCo/DUSt3R decoder block: self-attention, cross-attention to the other branch, MLP (pre-norm)."""

    def __init__(self, w: int, heads: int):
        super().__init__()
        self.n1, self.n2, self.nkv, self.n3 = (nn.LayerNorm(w) for _ in range(4))
        self.sa, self.ca = RAttn(w, heads), RAttn(w, heads)
        self.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, x, kv, px=None, pk=None):
        y = self.n1(x)
        x = x + self.sa(y, y, px, px)
        x = x + self.ca(self.n2(x), self.nkv(kv), px, pk)
        return x + self.mlp(self.n3(x))


class Dense(nn.Module):
    """DPT-like dense head (light): tokens (N, G, win) -> (N, cout, 56, 72) by pixel shuffle + 3x3 conv."""

    def __init__(self, win: int, cout: int, w: int = 256):
        super().__init__()
        self.cout = cout
        self.mlp = nn.Sequential(nn.LayerNorm(win), nn.Linear(win, w), nn.GELU(), nn.Linear(w, cout * UP * UP))
        self.conv = nn.Sequential(nn.Conv2d(cout, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, cout, 3, padding=1))

    def forward(self, x):
        N = len(x)
        y = self.mlp(x).transpose(1, 2).reshape(N, self.cout * UP * UP, GH, GW)
        y = F.pixel_shuffle(y.float(), UP)
        return y + self.conv(y)


def expp1(x):
    return 1 + torch.exp(x.clamp(max=20))


def embed_tokens(inp, pos, tokens):
    """tokens (B, k, 384, 14, 18) -> (B, k, 252, w)."""
    B, k = tokens.shape[:2]
    return inp(tokens.float().flatten(3).transpose(2, 3)) + pos


# ------------------------------------------------------------------ VGGT
class VGGTFaithful(nn.Module):
    name = "vggt_faithful"
    label = "VGGT (paper recipe, retrained on our rooms)"

    def __init__(self, w: int = 256, heads: int = 8, L: int = 4, cw: int = 128):
        super().__init__()
        self.inp = nn.Linear(FEAT, w)
        self.pos = nn.Parameter(torch.randn(1, GH * GW, w) * 0.02)
        self.cam_tok = nn.Parameter(torch.randn(2, 1, w) * 0.02)         # [frame 1, other frames]
        self.reg_tok = nn.Parameter(torch.randn(2, 4, w) * 0.02)
        self.frame = nn.ModuleList(Block(w, heads) for _ in range(L))
        self.glob = nn.ModuleList(Block(w, heads) for _ in range(L))
        self.cam_in = nn.Linear(w, cw)
        self.cam_blocks = nn.ModuleList(Block(cw, 4) for _ in range(4))
        self.cam_out = nn.Sequential(nn.LayerNorm(cw), nn.Linear(cw, 9))
        self.dense = Dense(L * w, 6)

    def forward(self, tokens):
        B, k = tokens.shape[:2]
        x = embed_tokens(self.inp, self.pos, tokens)
        sel = torch.ones(k, dtype=torch.long, device=x.device)
        sel[0] = 0
        x = torch.cat([self.cam_tok[sel].expand(B, -1, -1, -1), self.reg_tok[sel].expand(B, -1, -1, -1), x], 2)
        T, w = x.shape[2], x.shape[3]
        levels = []
        for fr, gl in zip(self.frame, self.glob):
            x = fr(x.reshape(B * k, T, w)).reshape(B, k, T, w)
            x = gl(x.reshape(B, k * T, w)).reshape(B, k, T, w)
            levels.append(x[:, :, 5:])
        c = self.cam_in(x[:, :, 0])
        for blk in self.cam_blocks:
            c = blk(c)
        g = self.cam_out(c).float()                                              # (B, k, 9)
        q = F.normalize(g[..., :4], dim=-1)
        d = self.dense(torch.cat(levels, -1).reshape(B * k, GH * GW, -1)).view(B, k, 6, OH, OW)
        return {"q": q, "t": g[..., 4:7], "fov": g[..., 7:9], "depth": torch.exp(d[:, :, 0].clamp(-10, 10)),
                "dconf": expp1(d[:, :, 1]), "pts": d[:, :, 2:5], "pconf": expp1(d[:, :, 5])}


# ------------------------------------------------------------------ CUT3R / Point3R common heads
class _Heads(nn.Module):
    def __init__(self, w: int, heads: int):
        super().__init__()
        self.head_self = Dense(w, 4)
        self.mod = nn.Linear(w, 2 * w)
        self.mnorm = nn.LayerNorm(w, elementwise_affine=False)
        self.mod_blocks = nn.ModuleList(Block(w, heads) for _ in range(2))
        self.head_world = Dense(w, 4)
        self.head_pose = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, 7))

    def heads(self, x):
        """x (B, 1 + G, w): pose token + image tokens -> dict of per-frame outputs."""
        z, f = x[:, 0], x[:, 1:]
        s = self.head_self(f)
        g, b = self.mod(z)[:, None].chunk(2, -1)
        fm = self.mnorm(f) * (1 + g) + b
        for blk in self.mod_blocks:
            fm = blk(fm)
        wo = self.head_world(fm)
        p = self.head_pose(z).float()
        return {"self": s[:, :3], "sconf": expp1(s[:, 3]), "world": wo[:, :3], "wconf": expp1(wo[:, 3]),
                "q": F.normalize(p[:, :4], dim=-1), "t": p[:, 4:]}


def stack_frames(outs):
    return {k: torch.stack([o[k] for o in outs], 1) for k in outs[0]}


class CUT3RFaithful(_Heads):
    name = "cut3r_faithful"
    label = "CUT3R (paper recipe, retrained on our rooms)"

    def __init__(self, w: int = 256, heads: int = 8, n_state: int = 256, L: int = 3, E: int = 2):
        super().__init__(w, heads)
        self.inp = nn.Linear(FEAT, w)
        self.pos = nn.Parameter(torch.randn(1, GH * GW, w) * 0.02)
        self.enc = nn.ModuleList(Block(w, heads) for _ in range(E))
        self.state0 = nn.Parameter(torch.randn(1, n_state, w) * 0.02)
        self.ztok = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.ray_in = nn.Sequential(nn.Linear(9, w), nn.GELU(), nn.Linear(w, w))
        self.ray_enc = nn.ModuleList(Block(w, heads) for _ in range(2))
        self.img_dec = nn.ModuleList(DecBlock(w, heads) for _ in range(L))
        self.st_dec = nn.ModuleList(DecBlock(w, heads) for _ in range(L))

    def forward(self, tokens, rays=None, is_ray=None):
        """tokens (B, k, 384, 14, 18) in time order; rays (B, k, 252, 9) raymaps (training); is_ray (k,) bool."""
        B, k = tokens.shape[:2]
        f_all = embed_tokens(self.inp, self.pos, tokens)
        state = self.state0.expand(B, -1, -1)
        outs = []
        for t in range(k):
            ray = is_ray is not None and bool(is_ray[t])
            if ray:
                f = self.ray_in(rays[:, t]) + self.pos
                for blk in self.ray_enc:
                    f = blk(f)
            else:
                f = f_all[:, t]
                for blk in self.enc:
                    f = blk(f)
            x = torch.cat([self.ztok.expand(B, -1, -1), f], 1)
            s = state
            for di, ds in zip(self.img_dec, self.st_dec):
                x, s = di(x, s), ds(s, x)
            if not ray:
                state = s                                                       # raymaps read, never write
            outs.append(self.heads(x))
        return stack_frames(outs)


class Point3RFaithful(_Heads):
    name = "point3r_faithful"
    label = "Point3R (paper recipe, retrained on our rooms)"

    def __init__(self, w: int = 256, heads: int = 8, L: int = 3, E: int = 2, n_pose: int = 8, grid: float = 20.0):
        super().__init__(w, heads)
        self.grid = grid
        self.inp = nn.Linear(FEAT, w)
        self.pos = nn.Parameter(torch.randn(1, GH * GW, w) * 0.02)
        self.enc = nn.ModuleList(Block(w, heads) for _ in range(E))
        self.m0 = nn.Linear(w, w)                                                # frame-0 memory embedding
        self.img_dec = nn.ModuleList(DecBlock(w, heads) for _ in range(L))
        self.mem_dec = nn.ModuleList(DecBlock(w, heads) for _ in range(L))
        self.pose_mem0 = nn.Parameter(torch.randn(1, n_pose, w) * 0.02)
        self.z0 = nn.Parameter(torch.randn(1, 1, w) * 0.02)                      # first frame's pose token
        self.pose_read = Block(w, heads)
        self.pose_write = Block(w, heads)
        self.enc_f = nn.Sequential(nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, w))
        self.enc_geo = nn.Sequential(nn.Linear(3 + 6 * 6, w), nn.GELU(), nn.Linear(w, w))
        self.geo_block = Block(w, heads)

    def fuse(self, P, M, Pn, Mn):
        """Point3R memory fusion (Eq. 10, 19): new pointers near an old one replace it by their mean."""
        span = (P.max(0).values - P.min(0).values) / self.grid
        delta = span.norm()
        d = torch.cdist(Pn.float(), P.float())
        dmin, j = d.min(1)
        hit = dmin < delta
        if hit.any():
            jj = j[hit]
            cnt = torch.zeros(len(P), device=P.device).index_add_(0, jj, torch.ones_like(jj, dtype=torch.float))
            sp = torch.zeros_like(P).index_add_(0, jj, Pn[hit].to(P.dtype))
            sm = torch.zeros(M.shape, device=M.device, dtype=torch.float).index_add_(0, jj, Mn[hit].float())
            upd = cnt > 0
            P = torch.where(upd[:, None], sp / cnt.clamp(min=1)[:, None], P)
            M = torch.where(upd[:, None], (sm / cnt.clamp(min=1)[:, None]).to(M.dtype), M)
        return torch.cat([P, Pn[~hit].to(P.dtype)]), torch.cat([M, Mn[~hit].to(M.dtype)])

    def forward(self, tokens, fuse: bool = True):
        """tokens (1, k, 384, 14, 18) in time order (one scene: memories differ in size)."""
        assert tokens.shape[0] == 1
        k = tokens.shape[1]
        f_all = embed_tokens(self.inp, self.pos, tokens)
        pose_mem = self.pose_mem0
        P = M = prev = None
        outs = []
        for t in range(k):
            f = f_all[:, t]
            for blk in self.enc:
                f = blk(f)
            z = self.z0 if t == 0 else self.pose_read(f.mean(1, keepdim=True), pose_mem)
            x = torch.cat([z, f], 1)
            if t == 0:
                mem, pm, px = self.m0(f), None, None
            else:
                mem, pm = M[None], P[None]
                px = torch.cat([torch.zeros(1, 1, 3, device=f.device), prev[None]], 1)
            for di, dm in zip(self.img_dec, self.mem_dec):
                x, mem = di(x, mem, px, pm), dm(mem, x, pm, px)
            o = self.heads(x)
            outs.append(o)
            pose_mem = self.pose_write(pose_mem, x[:, :1])
            Pn = F.avg_pool2d(o["world"].float(), UP)[0].flatten(1).T.detach()  # (G, 3) patch means
            Mn = self.enc_f(torch.cat([f, x[:, 1:]], -1))[0] + self.geo_block(self.enc_geo(point_code(Pn))[None])[0]
            if t == 0 or not fuse:
                P = Pn if P is None else torch.cat([P, Pn])
                M = Mn if M is None else torch.cat([M, Mn])
            else:
                P, M = self.fuse(P, M, Pn, Mn)
            prev = Pn
        return stack_frames(outs)


FAITHFUL = {m.name: m for m in (VGGTFaithful, CUT3RFaithful, Point3RFaithful)}
