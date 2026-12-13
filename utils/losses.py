"""Training losses for scene representations.

  info_nce(za, zb, groups, tau)   contrastive: the two view sets of the same room are a positive pair,
                                  every view set of every other room in the batch is a negative.
                                  Rooms from the same physical space are never used as negatives
                                  (they are the same place, so calling them "different" would be wrong).
  keep_loss(update, tokens, mask) relative squared change of the maps (= tokens + update) w.r.t. the
                                  original tokens: sum |update|^2 / sum |tokens|^2 over valid tokens.
                                  0 = unchanged, 1 = changed by as much as the tokens' own size.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(za: torch.Tensor, zb: torch.Tensor, groups: list | None = None, tau: float = 0.1):
    """za, zb (B, E) L2-normalised embeddings of the same B rooms -> (loss, top-1 accuracy)."""
    B = len(za)
    z = torch.cat([za, zb]).float()                          # (2B, E)
    sim = z @ z.T / tau
    i = torch.arange(2 * B, device=z.device)
    pos = (i + B) % (2 * B)                                  # the other view set of the same room
    drop = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    if groups is not None:
        ids = {g: n for n, g in enumerate(dict.fromkeys(groups))}
        g = torch.tensor([ids[x] for x in groups], device=z.device).repeat(2)
        drop |= (g[:, None] == g[None, :])                    # same physical space ...
        drop[i, pos] = False                                 # ... except the positive itself
    sim = sim.masked_fill(drop, float("-inf"))
    loss = F.cross_entropy(sim, pos)
    acc = (sim.argmax(1) == pos).float().mean()
    return loss, acc


def keep_loss(update: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """update = maps - tokens, tokens (B, K, D, Gh, Gw); mask (B, K) valid views -> relative squared change."""
    m = mask[:, :, None, None].float()
    num = (torch.linalg.vector_norm(update, dim=2, dtype=torch.float32) ** 2 * m).sum()
    with torch.no_grad():
        den = (torch.linalg.vector_norm(tokens, dim=2, dtype=torch.float32) ** 2 * m).sum()
    return num / den.clamp(min=1e-8)
