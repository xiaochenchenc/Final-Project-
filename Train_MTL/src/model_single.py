# src/model_single.py
# Simple single-task transformer for tables. Contains two wrappers:
#  - CauseModel: for multi-class cause classification
#  - SeverityModel: for severity prediction (3 classes)

import torch
import torch.nn as nn

from .model_raw_mtl import TransformerEncoderTable


class SingleTaskTransformer(nn.Module):
    """Transformer-based encoder with a single classification head."""
    def __init__(
        self,
        num_features: int,
        emb_dim: int,
        n_heads: int,
        n_layers: int,
        hidden: int,
        num_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = num_features
        self.emb_dim = emb_dim
        self.input_proj = nn.Linear(1, emb_dim)
        self.encoder = TransformerEncoderTable(emb_dim, n_heads, n_layers, max_len=512, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x, mask=None):
        # x: (B, num_features)
        x = x.unsqueeze(-1)  # (B, num_features, 1)
        x = self.input_proj(x)  # (B, num_features, emb_dim)
        enc = self.encoder(x, mask)
        pooled = enc.mean(dim=1)  # (B, emb_dim)
        out = self.head(pooled)
        return out


class CauseModel(SingleTaskTransformer):
    def __init__(self, num_features, emb_dim, n_heads, n_layers, num_causes, dropout=0.1):
        hidden = 512
        super().__init__(num_features, emb_dim, n_heads, n_layers, hidden, num_causes, dropout=dropout)


class SeverityModel(SingleTaskTransformer):
    def __init__(self, num_features, emb_dim, n_heads, n_layers, num_severity, dropout=0.1):
        hidden = 256
        super().__init__(num_features, emb_dim, n_heads, n_layers, hidden, num_severity, dropout=dropout)
