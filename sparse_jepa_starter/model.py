"""Sparse-to-dense frame-latent predictor: [B,K,768] -> [B,16,768]."""
import torch
from torch import nn


class SparseToDensePredictor(nn.Module):
    def __init__(self, 
                 dim: int = 768, 
                 target_frames: int = 16,
                 heads: int = 8, 
                 encoder_layers: int = 2,
                 decoder_layers: int = 2, 
                 dropout: float = 0.1
                 ):
        super().__init__()
        self.target_frames = target_frames
        self.dim = dim
        self.position = nn.Embedding(num_embeddings=target_frames, embedding_dim=dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.mask_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, 
            nhead=heads, 
            dim_feedforward=dim * 4,
            dropout=dropout, 
            batch_first=True,   
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)
        
        dec_layer = nn.TransformerDecoderLayer(
            d_model=dim, 
            nhead=heads, 
            dim_feedforward=dim * 4,
            dropout=dropout, 
            batch_first=True, 
            norm_first=True,
        )
        self.predictor = nn.TransformerDecoder(dec_layer, num_layers=decoder_layers)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, observed: torch.Tensor, observed_idx: torch.Tensor) -> torch.Tensor:
        """observed: [B,K,D]; observed_idx: [B,K] integers in [0,15]."""
        if observed.ndim != 3 or observed.shape[-1] != self.dim:
            raise ValueError(f"Expected observed [B,K,{self.dim}], got {tuple(observed.shape)}")
        if observed_idx.shape != observed.shape[:2]:
            raise ValueError("observed_idx must be [B,K]")
        if observed_idx.min().item() < 0 or observed_idx.max().item() >= self.target_frames:
            raise ValueError("Frame indices out of range")

        context = self.context_encoder(observed + self.position(observed_idx))
        target_idx = torch.arange(self.target_frames, device=observed.device)
        query = self.mask_token + self.position(target_idx)[None, :, :]
        query = query.expand(observed.shape[0], -1, -1)
        return self.output(self.predictor(tgt=query, memory=context))

if __name__ == "__main__":
    model = SparseToDensePredictor(dim=768, target_frames=16, heads=8, encoder_layers=2, decoder_layers=2, dropout=0.1)
    print(model.mask_token)