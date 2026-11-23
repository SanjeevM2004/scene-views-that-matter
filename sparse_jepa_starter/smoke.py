"""No downloads: verify 4/6/8 -> 16x768 and gradient flow."""
import torch
from model import SparseToDensePredictor


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = SparseToDensePredictor(
             dim=768, 
             target_frames=16,
             heads=8,
             encoder_layers=1,
             decoder_layers=1,
             dropout=0.1
    )
    for k in (4, 6, 8):
        observed = torch.randn(1, k, 768)
        idx = torch.linspace(0, 15, k).round().long().unsqueeze(0)
        prediction = model(observed, idx)
        assert prediction.shape == (1, 16, 768)
        loss = prediction.square().mean()
        model.zero_grad()
        loss.backward()
        assert model.mask_token.grad is not None
        print(f'K={k}: {tuple(observed.shape)} -> {tuple(prediction.shape)}; gradients OK')


if __name__ == '__main__':
    main()
