"""Cache frozen DINOv2 CLS features for 16 uniform frames per clip.

Output: {feats [N,16,768] fp16, labels [N], split [N] (1=train, 2=test, 0=unused),
         stems [N], classes [C]}. The student backbone in train.py is the frozen
teacher, so these 16 vectors are both the teacher targets and (at the selected
indices) the student's observed tokens.
"""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

from train import encode_frames
from video_data import TRANSFORM, decode_16, list_videos


def read_split(split_dir: Path, split: int):
    """HMDB51 split files: '<clip>.avi <0|1|2>' per line, one file per class."""
    table = {}
    for f in sorted(split_dir.glob(f'*_test_split{split}.txt')):
        for line in f.read_text().split('\n'):
            parts = line.split()
            if len(parts) == 2:
                table[Path(parts[0]).stem] = int(parts[1])
    if not table:
        raise FileNotFoundError(f'No *_test_split{split}.txt under {split_dir}')
    return table


class Clips(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            frames = decode_16(self.paths[i])
            return torch.stack([TRANSFORM(im) for im in frames]), i
        except Exception as exc:  # unreadable clip: skip, keep going
            print(f'SKIP {self.paths[i].name}: {exc}', flush=True)
            return None


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.stack([b[0] for b in batch]), torch.tensor([b[1] for b in batch])


def cache_pos_interpolation(model):
    """DINOv2 bicubically resizes its 37x37 position grid on every forward; with frozen
    weights the result per resolution is constant, and bicubic has no MPS kernel."""
    emb = model.embeddings
    original, memo = emb.interpolate_pos_encoding, {}

    def cached(embeddings, height, width):
        key = (height, width)
        if key not in memo:
            with torch.no_grad():
                memo[key] = original(embeddings, height, width).detach()
        return memo[key].to(embeddings.dtype)

    emb.interpolate_pos_encoding = cached


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--videos', required=True, help='root with one sub-directory per class')
    p.add_argument('--splits', required=True, help='dir with *_test_split1.txt files')
    p.add_argument('--split', type=int, default=1)
    p.add_argument('--checkpoint', default='facebook/dinov2-base')
    p.add_argument('--output', default='features/hmdb51_dinov2b.pt')
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--clips-per-batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--max-videos', type=int, default=0)
    args = p.parse_args()

    split = read_split(Path(args.splits), args.split)
    paths = [x for x in list_videos(args.videos, 0) if x.stem in split]
    if args.max_videos:
        paths = paths[:args.max_videos]
    classes = sorted({x.parent.name for x in paths})
    print(f'{len(paths)} clips, {len(classes)} classes, device={args.device}', flush=True)

    device = torch.device(args.device)
    model = AutoModel.from_pretrained(args.checkpoint).to(device).eval()
    cache_pos_interpolation(model)
    loader = DataLoader(Clips(paths), batch_size=args.clips_per_batch, num_workers=args.workers,
                        collate_fn=collate, persistent_workers=args.workers > 0)

    feats = torch.full((len(paths), 16, 768), float('nan'), dtype=torch.float16)
    done = torch.zeros(len(paths), dtype=torch.bool)
    for step, batch in enumerate(loader):
        if batch is None:
            continue
        video, idx = batch
        z = encode_frames(model, video.to(device), chunk_size=64)
        feats[idx] = z.float().cpu().half()
        done[idx] = True
        if step % 100 == 0:
            print(f'{int(done.sum())}/{len(paths)}', flush=True)

    keep = done.nonzero().squeeze(1)
    out = {
        'feats': feats[keep],
        'labels': torch.tensor([classes.index(paths[i].parent.name) for i in keep]),
        'split': torch.tensor([split[paths[i].stem] for i in keep]),
        'stems': [paths[i].stem for i in keep],
        'classes': classes,
        'checkpoint': args.checkpoint,
    }
    assert not torch.isnan(out['feats'].float()).any()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    s = out['split']
    print(f'Saved {args.output}: {tuple(out["feats"].shape)} train={int((s == 1).sum())} '
          f'test={int((s == 2).sum())} unused={int((s == 0).sum())} skipped={len(paths) - len(keep)}')


if __name__ == '__main__':
    main()
