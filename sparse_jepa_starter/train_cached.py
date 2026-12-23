"""Train the 4->16 predictor on cached teacher features (no labels, no video decoding).

Identical objective to train.py with a frozen student backbone: observed tokens are
the teacher's own tokens at the selected indices, so caching loses nothing.
"""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from model import SparseToDensePredictor
from train import loss_fn
from video_data import uniform_indices


def ln(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


def interp_batched(observed, idx, frames=16):
    """Linear interpolation from observed [B,K,D] at sorted per-sample idx [B,K] -> [B,T,D]."""
    b, k, _ = observed.shape
    t = torch.arange(frames, device=idx.device)[None].expand(b, -1).contiguous()
    r = torch.searchsorted(idx.contiguous(), t).clamp(max=k - 1)
    l = (r - 1).clamp(min=0)
    ir, il = idx.gather(1, r).float(), idx.gather(1, l).float()
    w = ((t - il) / (ir - il).clamp(min=1)).clamp(0, 1)[..., None]
    w = torch.where((ir == il)[..., None], torch.ones_like(w), w)
    take = lambda j: observed.gather(1, j[..., None].expand(-1, -1, observed.shape[-1]))
    return (1 - w) * take(l) + w * take(r)


class ResidualPredictor(nn.Module):
    """Predictor that starts as linear interpolation and learns a correction on top."""

    def __init__(self, **kw):
        super().__init__()
        self.base = SparseToDensePredictor(**kw)
        nn.init.zeros_(self.base.output[1].weight)
        nn.init.zeros_(self.base.output[1].bias)

    def forward(self, observed, observed_idx):
        return (interp_batched(observed, observed_idx, self.base.target_frames)
                + self.base(observed, observed_idx))


def build_predictor(residual, dim=768, frames=16):
    return (ResidualPredictor if residual else SparseToDensePredictor)(dim=dim, target_frames=frames)


def interp_tokens(z, idx):
    """Linear interpolation in time between observed tokens. z [B,16,D], idx [K] sorted."""
    idx = sorted(int(i) for i in idx)
    out = torch.empty_like(z)
    for t in range(z.shape[1]):
        if t <= idx[0]:
            out[:, t] = z[:, idx[0]]
        elif t >= idx[-1]:
            out[:, t] = z[:, idx[-1]]
        else:
            j = max(i for i in range(len(idx)) if idx[i] <= t)
            a, b = idx[j], idx[min(j + 1, len(idx) - 1)]
            w = 0.0 if a == b else (t - a) / (b - a)
            out[:, t] = (1 - w) * z[:, a] + w * z[:, b]
    return out


def nearest_tokens(z, idx):
    idx = torch.as_tensor(sorted(int(i) for i in idx))
    near = idx[(torch.arange(z.shape[1])[:, None] - idx[None]).abs().argmin(1)]
    return z[:, near]


@torch.no_grad()
def predict(model, z, idx, device, batch=256):
    """Predictor output with real tokens pasted back at observed slots (LN space)."""
    model.eval()
    outs = []
    for chunk in z.split(batch):
        chunk = chunk.to(device).float()
        index = torch.as_tensor(idx, device=device)[None].expand(chunk.shape[0], -1)
        pred = ln(model(chunk[:, idx], index))
        pred[:, idx] = ln(chunk[:, idx])
        outs.append(pred.cpu())
    return torch.cat(outs)


def masked_cosine(pred, target, idx):
    miss = [t for t in range(pred.shape[1]) if t not in set(int(i) for i in idx)]
    return F.cosine_similarity(ln(pred[:, miss]), ln(target[:, miss]), dim=-1).mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features/hmdb51_dinov2b.pt')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--mask', choices=['uniform', 'random'], default='uniform',
                   help='training-time observed indices; evaluation is always uniform')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--residual', action='store_true',
                   help='predict a correction on top of linear interpolation')
    p.add_argument('--pool', choices=['train', 'nontest'], default='train',
                   help="unlabeled clips for the predictor: split-1 train, or every non-test clip")
    p.add_argument('--output', default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    data = torch.load(args.features)
    feats, split = data['feats'].float(), data['split']
    train_all = feats[split == 1] if args.pool == 'train' else feats[split != 2]
    perm = torch.randperm(len(train_all))
    n_val = len(train_all) // 10            # predictor early stopping uses train videos only
    val, train = train_all[perm[:n_val]], train_all[perm[n_val:]]
    test = feats[split == 2]
    eval_idx = uniform_indices(args.k)
    print(f'train={len(train)} val={len(val)} test={len(test)} eval_idx={eval_idx}', flush=True)

    device = torch.device(args.device)
    model = build_predictor(args.residual).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    tag = f'{args.mask}{"_res" if args.residual else ""}{"_nontest" if args.pool == "nontest" else ""}'
    output = Path(args.output or f'checkpoints/cached_k{args.k}_{tag}.pt')
    output.parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        order = torch.randperm(len(train))
        for s in range(0, len(train), args.batch_size):
            z = train[order[s:s + args.batch_size]].to(device)
            b = z.shape[0]
            if args.mask == 'random':
                idx = torch.rand(b, 16, device=device).argsort(1)[:, :args.k].sort(1).values
            else:
                idx = torch.as_tensor(eval_idx, device=device)[None].expand(b, -1)
            observed = z.gather(1, idx[:, :, None].expand(-1, -1, 768))
            loss = loss_fn(model(observed, idx), z, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * b
        val_cos = masked_cosine(predict(model, val, eval_idx, device), val, eval_idx)
        if val_cos > best:
            best = val_cos
            torch.save({'temporal_model': model.state_dict(), 'k': args.k, 'mask': args.mask,
                        'residual': args.residual, 'pool': args.pool, 'tag': tag,
                        'epoch': epoch + 1, 'val_cos': val_cos}, output)
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f'epoch={epoch + 1} loss={total / len(train):.4f} val_masked_cos={val_cos:.4f}',
                  flush=True)

    model.load_state_dict(torch.load(output)['temporal_model'])
    print(f'\nbest val masked cos={best:.4f} -> {output}')
    print('Test masked-slot cosine to teacher (higher is better):')
    for name, z in [('predictor', predict(model, test, eval_idx, device)),
                    ('linear interp', interp_tokens(test, eval_idx)),
                    ('nearest copy', nearest_tokens(test, eval_idx)),
                    ('mean of observed', test[:, eval_idx].mean(1, keepdim=True).expand(-1, 16, -1))]:
        print(f'  {name:18s} {masked_cosine(z, test, eval_idx):.4f}')


if __name__ == '__main__':
    main()
