"""Does Student-4 + Predictor beat Student-4 alone downstream? Equal-capacity probes.

Every token input goes through the same attentive probe (one learned query, cross-
attention over tokens with learned temporal positions, LayerNorm, linear). Tokens are
per-token LayerNormed first, which is the space the predictor is trained in.
"""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from train_cached import build_predictor, interp_tokens, ln, masked_cosine, nearest_tokens, predict
from video_data import uniform_indices


class AttentiveProbe(nn.Module):
    def __init__(self, classes, dim=768, heads=12, frames=16, dropout=0.1):
        super().__init__()
        self.pos = nn.Embedding(frames, dim)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, classes))

    def forward(self, tokens, positions):
        x = tokens + self.pos(positions)[None]
        pooled, _ = self.attn(self.query.expand(x.shape[0], -1, -1), x, x)
        return self.head(pooled[:, 0])


class MeanLinear(nn.Module):
    def __init__(self, classes, dim=768):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, tokens, positions):
        return self.head(tokens.mean(1))


def stratified(labels, frac, seed):
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in labels.unique():
        members = (labels == c).nonzero().squeeze(1)
        n = max(1, round(frac * len(members)))
        keep.append(members[torch.randperm(len(members), generator=g)[:n]])
    return torch.cat(keep)


def run_probe(kind, xtr, ytr, xte, yte, positions, classes, seed, steps, device,
              lr=5e-4, batch=128):
    torch.manual_seed(seed)
    model = (AttentiveProbe(classes) if kind == 'attn' else MeanLinear(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xtr, ytr, pos = xtr.to(device), ytr.to(device), positions.to(device)
    g = torch.Generator(device='cpu').manual_seed(seed)
    model.train()
    for _ in range(steps):
        i = torch.randint(len(xtr), (min(batch, len(xtr)),), generator=g).to(device)
        loss = F.cross_entropy(model(xtr[i], pos), ytr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(c.to(device), pos).argmax(1).cpu() for c in xte.split(512)])
    return (pred == yte).float().mean().item() * 100


def load_predictor(path, device):
    ck = torch.load(path)
    model = build_predictor(ck.get('residual', False)).to(device)
    model.load_state_dict(ck['temporal_model'])
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features/hmdb51_dinov2b.pt')
    p.add_argument('--predictors', nargs='+',
                   default=['checkpoints/cached_k4_uniform.pt', 'checkpoints/cached_k4_random.pt',
                            'checkpoints/cached_k4_random_res.pt',
                            'checkpoints/cached_k4_random_res_nontest.pt'])
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--fracs', type=float, nargs='+', default=[0.1, 1.0])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--output', default='results/predictor_test.md')
    args = p.parse_args()

    device = torch.device(args.device)
    data = torch.load(args.features)
    feats, labels, split = data['feats'].float(), data['labels'], data['split']
    classes = len(data['classes'])
    idx = uniform_indices(args.k)
    all16 = torch.arange(16)

    # name -> (probe kind, tokens [N,T,768], positions [T])
    inputs = {
        'Teacher-16': ('attn', ln(feats), all16),
        f'Student-{args.k}': ('attn', ln(feats[:, idx]), torch.tensor(idx)),
        'Interp-16': ('attn', ln(interp_tokens(feats, idx)), all16),
    }
    assert torch.equal(inputs['Interp-16'][1][:, idx], inputs[f'Student-{args.k}'][1])
    for path in args.predictors:
        if Path(path).exists():
            ck = torch.load(path)
            name = f'Predictor-16 ({ck.get("tag", ck["mask"])})'
            inputs[name] = ('attn', predict(load_predictor(path, device), feats, idx, device), all16)
            assert torch.allclose(inputs[name][1][:, idx], inputs[f'Student-{args.k}'][1], atol=1e-3)
        else:
            print(f'missing predictor {path}, skipping')
    inputs[f'Student-{args.k} mean-pool linear'] = ('mean', ln(feats[:, idx]), torch.tensor(idx))
    inputs['Teacher-16 mean-pool linear'] = ('mean', ln(feats), all16)

    tr, te = split == 1, split == 2
    ytr, yte = labels[tr], labels[te]
    results = {}
    for name, (kind, x, pos) in inputs.items():
        for frac in args.fracs:
            accs = []
            for seed in args.seeds:
                sub = stratified(ytr, frac, seed)
                accs.append(run_probe(kind, x[tr][sub], ytr[sub], x[te], yte, pos, classes,
                                      seed, args.steps, device))
            t = torch.tensor(accs)
            results[(name, frac)] = (t.mean().item(), t.std().item() if len(t) > 1 else 0.0)
            print(f'{name:34s} labels={frac:4.0%}  top1={t.mean():5.1f} ± {results[(name, frac)][1]:.1f}',
                  flush=True)

    test = feats[te]
    latent = {'linear interp': interp_tokens(test, idx), 'nearest copy': nearest_tokens(test, idx)}
    for name, (_, x, _) in inputs.items():
        if name.startswith('Predictor'):
            latent[name] = x[te]

    s, i = f'Student-{args.k}', 'Interp-16'
    lines = [f'# Predictor test: HMDB51 split 1, frozen {data["checkpoint"]} CLS, K={args.k} idx={idx}',
             '', f'train clips={int(tr.sum())}, test clips={int(te.sum())}, seeds={args.seeds}, '
             f'probe steps={args.steps}', '', '## Downstream top-1 (%) on test split', '',
             '| input | ' + ' | '.join(f'{f:.0%} labels' for f in args.fracs) + ' |',
             '|---|' + '---|' * len(args.fracs)]
    for name in inputs:
        lines.append(f'| {name} | ' + ' | '.join(
            f'{results[(name, f)][0]:.1f} ± {results[(name, f)][1]:.1f}' for f in args.fracs) + ' |')
    lines += ['', '## Masked-slot cosine to teacher (test split, LN space)', '',
              '| method | cosine |', '|---|---|']
    lines += [f'| {k} | {masked_cosine(v, test, idx):.4f} |' for k, v in latent.items()]
    lines += ['', '## Decision rule (fixed before running)', '']
    for f in args.fracs:
        head = results[('Teacher-16', f)][0] - results[(s, f)][0]
        lines.append(f'- {f:.0%} labels: headroom Teacher-16 − {s} = {head:+.1f} pts '
                     f'({"OK" if head >= 2 else "< 2: dataset cannot separate methods"})')
        for name in inputs:
            if name.startswith('Predictor'):
                m, sd = results[(name, f)]
                vs_s, vs_i = m - results[(s, f)][0], m - results[(i, f)][0]
                lines.append(f'  - {name}: {vs_s:+.1f} vs {s}, {vs_i:+.1f} vs {i} (probe std {sd:.1f})')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
