"""Train JEPA-style temporal predictor against a frozen 16-frame DINOv2 teacher."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel

from model import SparseToDensePredictor
from video_data import VideoDataset


def encode_frames(backbone, x, chunk_size=4, require_grad=False):
    """x [B,T,3,224,224] -> one CLS latent per frame [B,T,768]."""
    b, t, c, h, w = x.shape
    x = x.reshape(b * t, c, h, w)
    outputs = []
    with torch.set_grad_enabled(require_grad):
        for chunk in x.split(chunk_size, dim=0):
            y = backbone(pixel_values=chunk).last_hidden_state[:, 0, :]
            outputs.append(y)
    return torch.cat(outputs, dim=0).reshape(b, t, -1)


def loss_fn(pred, target, observed_idx, context_weight=0.0):
    """Predict target *missing* time positions; optional context-position loss."""
    b, t, dim = pred.shape
    missing = torch.ones((b, t), device=pred.device, dtype=torch.bool)
    missing.scatter_(1, observed_idx, False)
    p = F.layer_norm(pred.float(), (dim,))
    z = F.layer_norm(target.float().detach(), (dim,))
    miss_p, miss_z = p[missing], z[missing]
    loss = F.smooth_l1_loss(miss_p, miss_z) + (1 - F.cosine_similarity(miss_p, miss_z, dim=-1)).mean()
    if context_weight:
        seen = ~missing
        loss = loss + context_weight * F.smooth_l1_loss(p[seen], z[seen])
    return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', required=True)
    parser.add_argument('--k', type=int, choices=[4, 6, 8], required=True)
    parser.add_argument('--selection-json', default=None,
                        help='Optional WFS selections: clip_stem -> K -> indices in 0..15')
    parser.add_argument('--checkpoint', default='facebook/dinov2-base')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max-videos', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--chunk-size', type=int, default=4)
    parser.add_argument('--train-student-backbone', action='store_true',
                        help='Update student DINOv2 weights, not just temporal encoder/predictor')
    parser.add_argument('--context-weight', type=float, default=0.0)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(args.device)
    torch.manual_seed(42)

    ds = VideoDataset(args.videos, k=args.k, selection_json=args.selection_json,
                      max_videos=args.max_videos)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=device.type == 'cuda')

    teacher = AutoModel.from_pretrained(args.checkpoint).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    dim = teacher.config.hidden_size
    if dim != 768:
        raise ValueError(f'This implementation assumes D=768, checkpoint produces D={dim}')

    if args.train_student_backbone:
        student_backbone = AutoModel.from_pretrained(args.checkpoint).to(device).train()
    else:
        student_backbone = teacher  # Frozen image encoder; only temporal model trains

    temporal_student = SparseToDensePredictor(dim=dim, target_frames=16).to(device)
    params = list(temporal_student.parameters())
    if args.train_student_backbone:
        params += list(student_backbone.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    output = Path(args.output or f'checkpoints/sparse_k{args.k}.pt')
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        temporal_student.train()
        epoch_loss = 0.0
        for video, indices in loader:
            video = video.to(device, non_blocking=True)
            indices = indices.to(device)
            b, _, c, h, w = video.shape
            selected = video.gather(1, indices[:, :, None, None, None].expand(-1, -1, c, h, w))

            with torch.no_grad():
                targets = encode_frames(teacher, video, args.chunk_size, require_grad=False)
            if args.train_student_backbone:
                observed = encode_frames(student_backbone, selected, args.chunk_size, require_grad=True)
            else:
                # A distinct trainable temporal student receives frozen DINOv2 features.
                with torch.no_grad():
                    observed = encode_frames(student_backbone, selected, args.chunk_size)

            predictions = temporal_student(observed, indices)
            assert predictions.shape == targets.shape == (b, 16, 768)
            loss = loss_fn(predictions, targets, indices, context_weight=args.context_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item()

        average = epoch_loss / len(loader)
        print(f'epoch={epoch+1}/{args.epochs} K={args.k} loss={average:.5f}', flush=True)
        payload = {
            'epoch': epoch + 1, 'k': args.k, 'temporal_model': temporal_student.state_dict(),
            'checkpoint': args.checkpoint,
            'train_student_backbone': args.train_student_backbone,
            'student_backbone': student_backbone.state_dict() if args.train_student_backbone else None,
        }
        torch.save(payload, output)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
