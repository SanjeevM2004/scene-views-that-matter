"""Controlled SOTA baselines: the cross-view mixer of our fusion model (models/depth_fuse.py) swapped for the
mixing idea of a published 3D foundation model. Everything else is IDENTICAL to ours: frozen DINOv2-S
tokens + camera rays, distilled depth-AE embedding, geometry stream, scene memory, readout, near-hidden
training data and losses (eval/train_fuse.py). So any gap between them is caused by the mixer alone.

  mix_none    no cross-view mixing (control: what the shared parts do on their own)
  mix_vggt    VGGT (Wang et al., CVPR 2025): alternating frame attention (within a view) and GLOBAL attention
              over all k*G patches of all views. Cost O((kG)^2).
  mix_cut3r   CUT3R (Wang et al., CVPR 2025): a persistent STATE of learnable tokens, updated view by view
              (causal): the view reads the state, then the state reads the view. Cost O(k G S).
  mix_point3r Point3R (Wu et al., 2025): an explicit SPATIAL POINTER MEMORY: memory items carry a 3D position;
              each view attends to all pointers (with 3D position codes), then pointers read the view and new
              patches are inserted / merged into the pointer of their voxel. Cost O(k G P).
  ours        image x depth-prior attention: patches of other views in the same 3D cell, logit = image
              similarity + beta log P(same place). Cost O(k G m).

Stated simplifications: same small width (256) and frozen encoder for all; poses are given; CUT3R / Point3R are
causal in the order the views are given (as in the originals); Point3R's 3D RoPE is replaced by the Fourier
point code used everywhere else in this repo; its learned pointer merge is replaced by a mean merge per 20 cm
voxel after a learned pointer update.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.depth_fuse import DinoV2DepthFuse
from models.fusion import Block
from models.two_stream import FREQS, point_code


class _Mixer(DinoV2DepthFuse):
    """Base: drops our geometry-prior attention blocks, keeps everything else."""

    def __init__(self, variant: str = "vits14", width: int = 256, ckpt: str | None = "default", **kw):
        super().__init__(variant=variant, width=width, ckpt=None, **kw)
        del self.cross
        self.build(width)
        self._load(ckpt)

    def build(self, w: int):
        pass


class DinoV2MixNone(_Mixer):
    name = "dinov2_mix_none"
    label = "Shared parts, no cross-view mixing (control)"

    def mix(self, s, pts, sig, view, k):
        return s


class DinoV2MixVGGT(_Mixer):
    name = "dinov2_mix_vggt"
    label = "VGGT mixer (global attention) in our pipeline"

    def build(self, w):
        self.frame = Block(w, 8)
        self.glob = Block(w, 8)

    def mix(self, s, pts, sig, view, k):
        h = self.frame(s.view(k, -1, s.shape[-1]))                    # within each view
        return self.glob(h.reshape(1, -1, s.shape[-1]))[0]              # across all patches of all views


class DinoV2MixCUT3R(_Mixer):
    name = "dinov2_mix_cut3r"
    label = "CUT3R mixer (recurrent state) in our pipeline"

    def build(self, w, n_state: int = 256):
        self.state0 = nn.Parameter(torch.randn(1, n_state, w) * 0.02)
        self.read_s = Block(w, 8)          # view tokens <- state
        self.write_s = Block(w, 8)         # state <- view tokens

    def mix(self, s, pts, sig, view, k):
        x = s.view(k, -1, s.shape[-1])
        S = self.state0.to(s.dtype)
        out = []
        for t in range(k):                                               # causal, view by view
            xt = self.read_s(x[t:t + 1], S)
            S = self.write_s(S, xt)
            out.append(xt[0])
        return torch.cat(out)


class DinoV2MixPoint3R(_Mixer):
    name = "dinov2_mix_point3r"
    label = "Point3R mixer (3D pointer memory) in our pipeline"

    def build(self, w, voxel: float = 0.2):
        self.voxel = voxel
        self.ppos = nn.Sequential(nn.Linear(3 + 6 * len(FREQS), w), nn.GELU(), nn.Linear(w, w))
        self.read_p = Block(w, 8)          # view tokens <- pointers (with 3D position codes)
        self.write_p = Block(w, 8)         # pointers <- view tokens

    def mix(self, s, pts, sig, view, k):
        w = s.shape[-1]
        x = s.view(k, -1, w)
        P = pts.detach().float().view(k, -1, 3)
        code = self.ppos(point_code(P.reshape(-1, 3)).to(s.dtype)).view(k, -1, w)
        mem_f = mem_p = mem_key = None
        out = []
        for t in range(k):
            if mem_f is None:
                xt = x[t]
            else:
                mc = self.ppos(point_code(mem_p).to(s.dtype))
                xt = self.read_p((x[t] + code[t])[None], (mem_f + mc)[None])[0] - code[t]
                mem_f = self.write_p((mem_f + mc)[None], (xt + code[t])[None])[0] - mc
            out.append(xt)
            # insert / merge this view's patches into the pointer of their voxel (mean merge)
            key = self._key(P[t])
            if mem_f is None:
                allf, allp, allk, cnt = xt, P[t], key, torch.ones(len(key), device=s.device)
            else:
                allf = torch.cat([mem_f * mem_n[:, None].to(mem_f.dtype), xt])
                allp = torch.cat([mem_p * mem_n[:, None], P[t]])
                allk = torch.cat([mem_key, key])
                cnt = torch.cat([mem_n, torch.ones(len(key), device=s.device)])
            uk, inv = torch.unique(allk, return_inverse=True)
            n = torch.zeros(len(uk), device=s.device).index_add_(0, inv, cnt)
            f = torch.zeros(len(uk), w, device=s.device, dtype=allf.dtype).index_add_(0, inv, allf)
            p = torch.zeros(len(uk), 3, device=s.device).index_add_(0, inv, allp)
            mem_f, mem_p, mem_key, mem_n = f / n[:, None].to(f.dtype), p / n[:, None], uk, n
        return torch.cat(out)

    def _key(self, p):
        c = torch.floor(p / self.voxel).long().clamp(-1000, 1000) + 1000
        return (c[:, 0] * 2001 + c[:, 1]) * 2001 + c[:, 2]
