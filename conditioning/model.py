"""Shared attention encoder, fixed-length visual summaries and mixed-task answer heads."""

import torch
from torch import nn
from torch.nn import functional as F


class AnswerModel(nn.Module):
    def __init__(self, features, tokens=8, mode="mix", width=256):
        super().__init__()
        self.mode, self.tokens = mode, tokens
        self.question = nn.Linear(features, width)
        self.numeric = nn.Linear(width * 2, 4)
        self.option = nn.Linear(features, width)
        self.choice = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
        if mode == "question":
            return
        self.patch = nn.Linear(features, width)
        self.pose = nn.Linear(9, width)
        self.position = nn.Parameter(torch.randn(4, width) * 0.02)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        if mode in {"mix", "concat"}:
            self.queries = nn.Parameter(torch.randn(tokens, width) * 0.02)
            self.guide = nn.Linear(features, width, bias=False)
            self.aggregate = nn.MultiheadAttention(width, 4, batch_first=True)
        if mode == "concat":
            self.combine = nn.Linear(width * 2, width)

    def forward(self, b, gate=None):
        q = self.question(b["text"])
        stats = {}
        if self.mode == "question":
            read = torch.zeros_like(q)
        else:
            x = self.patch(b["grid"]) + self.position + self.pose(b["pose"])[:, :, None]
            mask = torch.arange(x.size(1), device=x.device)[None, :] >= b["ks"][:, None]
            mask = mask.repeat_interleave(4, dim=1)
            x = x.flatten(1, 2)
            read_mask = None
            if self.mode == "direct":
                summary, read_mask = x, mask
            elif self.mode == "mean":
                summary = x.masked_fill(mask[:, :, None], 0).sum(1, keepdim=True) / (
                    4 * b["ks"][:, None, None]
                )
            else:
                z = self.queries.expand(len(x), -1, -1)
                queries = torch.cat((z, z + self.guide(b["guide"])[:, None]), dim=1)
                # No query residual. The guided question only changes attention weights.
                values = self.aggregate(queries, x, x, key_padding_mask=mask, need_weights=False)[0]
                g, h = F.normalize(values, dim=-1, eps=1e-8).chunk(2, dim=1)
                alpha = b["alpha"] if gate is None else gate(b["text"], g, b["ks"])
                mixed = (
                    (1 - alpha[:, None, None]) * g + alpha[:, None, None] * h
                    if self.mode == "mix"
                    else self.combine(torch.cat((g, h), dim=-1))
                )
                summary = F.normalize(mixed, dim=-1, eps=1e-8)
                stats = {
                    "similarity": (g * h).sum(-1).mean(1),
                    "min_norm": mixed.norm(dim=-1).amin(1),
                    "alpha_used": alpha,
                }
            read = self.read(
                q[:, None], summary, summary, key_padding_mask=read_mask, need_weights=False
            )[0][:, 0]
        joint = torch.cat((q, read), dim=-1)
        numeric = self.numeric(joint)
        scores = (self.choice(joint)[:, None] * self.option(b["opts"])).sum(-1) / q.size(-1) ** 0.5
        return numeric, scores.masked_fill(~b["valid"], -torch.inf), stats


class WeightGate(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features + width + 1, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, question, global_tokens, k):
        x = torch.cat((question, global_tokens.mean(1), k.float().log()[:, None]), dim=-1)
        return self.net(x).squeeze(1).sigmoid()


def loss_for(output, b):
    numeric, choices, _ = output
    num = b["task"] < 4
    loss = numeric.new_zeros(())
    if num.any():
        pred = numeric[num].gather(1, b["task"][num, None]).flatten()
        loss = loss + F.smooth_l1_loss(pred, b["target"][num], reduction="sum")
    if (~num).any():
        loss = loss + F.cross_entropy(choices[~num], b["target"][~num].long(), reduction="sum")
    return loss / len(num)
