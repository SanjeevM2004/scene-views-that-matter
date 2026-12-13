"""CUT3R-style and Point3R-style architectures, scaled down and trained on OUR rooms exactly like the
VGGT-style baseline (models/vggt_mini.py, eval/train_geo.py): same frozen DINOv2-S tokens + camera rays,
same width (256), same depth head, readout and losses as VGGT-style. NONE of our ideas are given to them
(no near-hidden data, no depth autoencoder, no scene-memory query for unseen space, no depth-prior fusion).
Only the published cross-view mechanism differs:

  CUT3R-style  (Wang et al., CVPR 2025, "Continuous 3D Perception Model with Persistent State")
      a persistent state of S learnable tokens, updated view by view (causal): per view, frame attention,
      then the view reads the state and the state reads the view. 2 rounds per view (6 blocks, as VGGT-style's 3 pairs).
  Point3R-style (Wu et al., 2025, "Streaming 3D Reconstruction with Explicit Spatial Pointer Memory")
      an explicit pointer memory: items with a 3D position (from the model's own per-view depth estimate)
      and a feature. Per view: 3 rounds of frame attention + reading all pointers (3D position codes on
      both sides); then the view's patches are inserted into the memory, merged (mean) per 30 cm voxel (the cell size our model uses).
      (A learned rewrite of every pointer at every view was dropped: it costs O(k^2 G) on a growing memory.)

Stated simplifications (as for VGGT-style): poses given, frozen small encoder, 200 training rooms; CUT3R's
raymap query of unseen views and Point3R's 3D RoPE are not reproduced (Fourier point code instead).
Training: python eval/train_geo.py --model dinov2_cut3rmini | dinov2_point3rmini
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import Block
from models.two_stream import FREQS, point_code
from models.vggt_mini import DinoV2VGGTMini


class DinoV2CUT3RMini(DinoV2VGGTMini):
    name = "dinov2_cut3rmini"
    label = "CUT3R-style (recurrent state), trained on our data"

    def __init__(self, variant: str = "vits14", width: int = 256, heads: int = 8, rounds: int = 2,
                 n_state: int = 256, ckpt: str | None = "default"):
        super().__init__(variant=variant, width=width, heads=heads, pairs=rounds, ckpt=None)
        del self.glob
        self.state0 = nn.Parameter(torch.randn(1, n_state, width) * 0.02)
        self.sread = nn.ModuleList(Block(width, heads) for _ in range(rounds))    # view  <- state
        self.swrite = nn.ModuleList(Block(width, heads) for _ in range(rounds))   # state <- view
        self._load(ckpt)

    def mix_room(self, h, rays, k, G):
        S = self.state0.to(h.dtype)
        out = []
        for t in range(k):                                       # causal, view by view
            x = h[t:t + 1]
            for fr, rd, wr in zip(self.frame, self.sread, self.swrite):
                x = fr(x)
                x = rd(x, S)
                S = wr(S, x)
            out.append(x[0])
        return torch.stack(out)

    def mix_batch(self, h0, rays, ks, G):
        """Same as mix_room, all rooms at once: view t of every room is processed together; a room whose
        views are used up keeps its state."""
        B, K = h0.shape[:2]
        S = self.state0.to(h0.dtype).expand(B, -1, -1)
        out = []
        for t in range(max(ks)):
            act = torch.tensor([t < k for k in ks], device=h0.device)[:, None, None]
            x = h0[:, t]
            for fr, rd, wr in zip(self.frame, self.sread, self.swrite):
                x = fr(x)
                x = rd(x, S)
                S = torch.where(act, wr(S, x), S)
            out.append(x)
        out += [torch.zeros_like(h0[:, 0])] * (K - len(out))
        return torch.stack(out, 1)


class DinoV2Point3RMini(DinoV2VGGTMini):
    name = "dinov2_point3rmini"
    label = "Point3R-style (3D pointer memory), trained on our data"

    def __init__(self, variant: str = "vits14", width: int = 256, heads: int = 8, rounds: int = 3,
                 voxel: float = 0.3, ckpt: str | None = "default"):
        super().__init__(variant=variant, width=width, heads=heads, pairs=rounds, ckpt=None)
        del self.glob
        self.voxel = voxel
        self.ppos = nn.Sequential(nn.Linear(3 + 6 * len(FREQS), width), nn.GELU(), nn.Linear(width, width))
        self.pread = nn.ModuleList(Block(width, heads) for _ in range(rounds))    # view     <- pointers
        self._load(ckpt)

    def _key(self, p):
        c = torch.floor(p / self.voxel).long().clamp(-1000, 1000) + 1000
        return (c[:, 0] * 2001 + c[:, 1]) * 2001 + c[:, 2]

    def mix_room(self, h, rays, k, G):
        w = h.shape[-1]
        dev = h.device
        mem_f = mem_p = mem_k = mem_n = None
        out = []
        for t in range(k):
            x = h[t:t + 1]
            mkv = None if mem_f is None else mem_f[None] + self.ppos(point_code(mem_p).to(h.dtype))[None]
            for i, fr in enumerate(self.frame):
                x = fr(x)
                if i == 0:                                       # the view's own 3D points (own depth estimate)
                    with torch.no_grad():
                        p = F.softmax(self.dhead(torch.cat([h[t], self.nw(x[0])], -1)).float(), -1)
                        d = (p * self.log_bins.exp()).sum(-1, keepdim=True)
                        P = rays[t, :, 3:6].float() + d * rays[t, :, 0:3].float()
                    code = self.ppos(point_code(P).to(x.dtype))[None]
                if mkv is not None:
                    x = self.pread[i](x + code, mkv) - code
            xt = x[0]
            out.append(xt)
            key = self._key(P)                                   # insert / merge per voxel
            one = torch.ones(len(key), device=dev)
            if mem_f is None:
                allf, allp, allk, cnt = xt, P, key, one
            else:
                allf = torch.cat([mem_f * mem_n[:, None].to(mem_f.dtype), xt])
                allp = torch.cat([mem_p * mem_n[:, None], P])
                allk, cnt = torch.cat([mem_k, key]), torch.cat([mem_n, one])
            uk, inv = torch.unique(allk, return_inverse=True)
            n = torch.zeros(len(uk), device=dev).index_add_(0, inv, cnt)
            f = torch.zeros(len(uk), w, device=dev, dtype=allf.dtype).index_add_(0, inv, allf)
            pp = torch.zeros(len(uk), 3, device=dev).index_add_(0, inv, allp)
            mem_f, mem_p, mem_k, mem_n = f / n[:, None].to(f.dtype), pp / n[:, None], uk, n
        return torch.stack(out)

    def mix_batch(self, h0, rays, ks, G):
        """Same as mix_room, all rooms at once (pointer memories padded to the longest, masked)."""
        B, K, _, w = h0.shape
        dev = h0.device
        mems = [None] * B                                        # per room: (feat, pos, key, count)
        out = []
        for t in range(max(ks)):
            act = [t < k for k in ks]
            x = h0[:, t]
            mkv = None
            if any(m is not None for m in mems):                 # padded pointer memory: built once per view
                n = max(len(m[0]) if m is not None else 1 for m in mems)
                n = -(-n // 1024) * 1024                         # size buckets: the allocator reuses blocks
                mf = h0.new_zeros(B, n, w)
                mp = torch.zeros(B, n, 3, device=dev)
                km = torch.zeros(B, n, dtype=torch.bool, device=dev)
                for b, m in enumerate(mems):
                    if m is not None:
                        mf[b, :len(m[0])], mp[b, :len(m[0])], km[b, :len(m[0])] = m[0], m[1], True
                km[:, 0] |= ~km.any(1)                           # rooms without memory: dummy key, ignored
                mkv = mf + self.ppos(point_code(mp.reshape(-1, 3)).to(h0.dtype)).view(B, n, w)
                has = torch.tensor([m is not None for m in mems], device=dev)[:, None, None]
            for i, fr in enumerate(self.frame):
                x = fr(x)
                if i == 0:
                    with torch.no_grad():
                        p = F.softmax(self.dhead(torch.cat([h0[:, t], self.nw(x)], -1)).float(), -1)
                        d = (p * self.log_bins.exp()).sum(-1, keepdim=True)
                        P = rays[:, t, :, 3:6].float() + d * rays[:, t, :, 0:3].float()     # (B, G, 3)
                    code = self.ppos(point_code(P.reshape(-1, 3)).to(x.dtype)).view(B, G, w)
                if mkv is not None:
                    x = torch.where(has, self.pread[i](x + code, mkv, km) - code, x)
            out.append(x)
            if t % 8 == 7 and torch.cuda.is_available() and                     torch.cuda.memory_reserved() > 2 * torch.cuda.memory_allocated() + 2 ** 30:
                torch.cuda.empty_cache()                         # growing memory fragments the cache
            for b in range(B):                                   # insert / merge per voxel, per room
                if not act[b]:
                    continue
                key = self._key(P[b])
                one = torch.ones(len(key), device=dev)
                m = mems[b]
                if m is None:
                    allf, allp, allk, cnt = x[b], P[b], key, one
                else:
                    allf = torch.cat([m[0] * m[3][:, None].to(m[0].dtype), x[b]])
                    allp = torch.cat([m[1] * m[3][:, None], P[b]])
                    allk, cnt = torch.cat([m[2], key]), torch.cat([m[3], one])
                uk, inv = torch.unique(allk, return_inverse=True)
                cn = torch.zeros(len(uk), device=dev).index_add_(0, inv, cnt)
                f = torch.zeros(len(uk), w, device=dev, dtype=allf.dtype).index_add_(0, inv, allf)
                pp = torch.zeros(len(uk), 3, device=dev).index_add_(0, inv, allp)
                mems[b] = (f / cn[:, None].to(f.dtype), pp / cn[:, None], uk, cn)
        out += [torch.zeros_like(h0[:, 0])] * (K - len(out))
        return torch.stack(out, 1)
