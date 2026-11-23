"""Scene encoder, predictor and attentive probe for experiment 1.

Shapes (B batch, K context views, T target views, D=768 DINOv2, d=384):
  context feats [B,K,D] -> in_proj [B,K,d] (+ pose code) -> concat 8 latents
  [B,K+8,d] -> transformer -> z = latents [B,8,d]
  target poses [B,T,4,4] -> pose code + query token [B,T,d]
  -> cross-attend to z only -> [B,T,d] -> [B,T,D] prediction
"""
import torch
from torch import nn
from torch.nn import functional as F

from .poses import normalize_poses, pose_to_vec


class PoseEncoder(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, poses: torch.Tensor) -> torch.Tensor:          # [...,4,4] -> [...,d]
        return self.net(pose_to_vec(poses))


class CrossAttnBlock(nn.Module):
    """Queries attend to memory (z) only; no self-attention between queries."""

    def __init__(self, d: int, heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp_ratio), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d * mlp_ratio, d))

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        h = self.norm_q(q)
        q = q + self.attn(h, mem, mem, need_weights=False)[0]
        return q + self.mlp(self.norm_mlp(q))


class MultiViewPredictor(nn.Module):
    def __init__(self, feat_dim=768, d=384, n_latents=8, enc_layers=4,
                 pred_layers=2, heads=6, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.feat_dim, self.d, self.n_latents = feat_dim, d, n_latents
        self.in_norm = nn.LayerNorm(feat_dim)
        self.in_proj = nn.Linear(feat_dim, d)
        self.pose_enc = PoseEncoder(d)          # shared by context tokens and target queries
        self.latents = nn.Parameter(torch.randn(1, n_latents, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * mlp_ratio, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.query_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pred_blocks = nn.ModuleList(
            [CrossAttnBlock(d, heads, mlp_ratio, dropout) for _ in range(pred_layers)])
        self.pred_norm = nn.LayerNorm(d)
        self.pred_out = nn.Linear(d, feat_dim)

    def encode(self, ctx_feats: torch.Tensor, ctx_poses_n: torch.Tensor) -> torch.Tensor:
        """ctx_feats [B,K,D], normalized ctx poses [B,K,4,4] -> z [B,L,d]."""
        x = self.in_proj(self.in_norm(ctx_feats)) + self.pose_enc(ctx_poses_n)
        x = torch.cat([self.latents.expand(x.shape[0], -1, -1), x], dim=1)
        x = self.encoder(x)
        return self.enc_norm(x[:, : self.n_latents])

    def predict(self, z: torch.Tensor, tgt_poses_n: torch.Tensor) -> torch.Tensor:
        """z [B,L,d], normalized target poses [B,T,4,4] -> predicted features [B,T,D]."""
        q = self.query_token + self.pose_enc(tgt_poses_n)
        for blk in self.pred_blocks:
            q = blk(q, z)
        return self.pred_out(self.pred_norm(q))

    def encode_views(self, ctx_feats, ctx_poses):
        """Raw (world-frame) context poses -> z. Used by probes."""
        return self.encode(ctx_feats, normalize_poses(ctx_poses))

    def forward(self, ctx_feats, ctx_poses, tgt_poses):
        ctx_n, tgt_n = normalize_poses(ctx_poses, tgt_poses)
        z = self.encode(ctx_feats, ctx_n)
        return self.predict(z, tgt_n), z


def target_features(feats: torch.Tensor) -> torch.Tensor:
    """Frozen target: layer norm without affine parameters."""
    return F.layer_norm(feats.float(), (feats.shape[-1],))


def prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred.float(), target_features(target))


class AttentiveProbe(nn.Module):
    """Same probe for every row: tokens [B,N,in_dim] -> logits [B,C]."""

    def __init__(self, in_dim: int, n_classes: int, d: int = 384, heads: int = 6):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        kv = self.proj(self.norm(tokens))
        q = self.query.expand(tokens.shape[0], -1, -1)
        h = self.attn(q, kv, kv, need_weights=False)[0].squeeze(1)
        return self.head(self.out_norm(h))
