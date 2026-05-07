# src/modules.py
# Transformer
import torch
from torch import nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=500):
        super().__init__()
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(self, x, mask=None):
        attn_out, _ = self.attn(x, x, x, key_padding_mask=mask)
        x = self.norm(x + attn_out)
        x = self.norm(x + self.ff(x))
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, dim, heads, layers, max_len=256, emb_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        if emb_matrix is not None:
            self.embedding.weight.data.copy_(emb_matrix)
        self.pos = PositionalEncoding(dim, max_len)
        self.layers = nn.ModuleList([SelfAttentionBlock(dim, heads) for _ in range(layers)])

    def forward(self, x, mask=None):
        x = self.pos(self.embedding(x))
        for layer in self.layers:
            x = layer(x, mask)
        return x


class CBAM1d(nn.Module):
    """
    CBAM (Woo et al., ECCV 2018) for 1D sequence layout (B, C, L).
    Channel attention pools over length; spatial attention mixes channels per position.
    """

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        if spatial_kernel % 2 == 0 or spatial_kernel < 1:
            raise ValueError("spatial_kernel must be a positive odd integer")
        mid = max(channels // reduction, 4)
        self.ca_mlp = nn.Sequential(
            nn.Conv1d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, kernel_size=1, bias=False),
        )
        pad = spatial_kernel // 2
        self.sa_conv = nn.Conv1d(2, 1, kernel_size=spatial_kernel, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        avg_c = torch.mean(x, dim=2, keepdim=True)
        max_c, _ = torch.max(x, dim=2, keepdim=True)
        ca = torch.sigmoid(self.ca_mlp(avg_c) + self.ca_mlp(max_c))
        x = x * ca
        avg_s = torch.mean(x, dim=1, keepdim=True)
        max_s, _ = torch.max(x, dim=1, keepdim=True)
        sa = torch.sigmoid(self.sa_conv(torch.cat([avg_s, max_s], dim=1)))
        return x * sa
