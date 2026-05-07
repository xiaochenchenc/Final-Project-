import torch
import torch.nn as nn
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional

from .modules import PositionalEncoding, CBAM1d


@dataclass
class SingleTaskAblationConfig:
    use_pos_encoding: bool = True
    transformer_layers: int = 2
    pooling: str = "mean"  # mean|max|cls
    pre_head_layernorm: bool = False
    addon_module: str = "none"  # none|cnn|bigru|cbam
    cnn_kernel_size: int = 3
    bigru_layers: int = 1
    dropout: float = 0.1

    def validate(self):
        if self.pooling not in ("mean", "max", "cls"):
            raise ValueError(f"pooling must be mean|max|cls, got {self.pooling}")
        if self.transformer_layers < 0:
            raise ValueError("transformer_layers must be >= 0")
        if self.addon_module not in ("none", "cnn", "bigru", "cbam"):
            raise ValueError(f"addon_module must be none|cnn|bigru|cbam, got {self.addon_module}")
        if int(self.cnn_kernel_size) <= 0 or int(self.cnn_kernel_size) % 2 == 0:
            raise ValueError("cnn_kernel_size must be a positive odd integer")
        if int(self.bigru_layers) <= 0:
            raise ValueError("bigru_layers must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SingleTaskAblationConfig":
        return SingleTaskAblationConfig(**d)


class _TransformerEncoderTableOptional(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_layers: int, max_len: int, dropout: float, use_pos: bool):
        super().__init__()
        self.pos = PositionalEncoding(dim, max_len) if use_pos else nn.Identity()
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=dim,
                    nhead=n_heads,
                    dim_feedforward=4 * dim,
                    dropout=dropout,
                    activation="relu",
                    batch_first=True,
                    norm_first=False,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x, mask=None):
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=mask)
        return x


class SingleTaskTransformerAblation(nn.Module):
    def __init__(
        self,
        num_features: int,
        emb_dim: int,
        n_heads: int,
        hidden: int,
        num_classes: int,
        cfg: SingleTaskAblationConfig,
    ):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.input_proj = nn.Linear(1, emb_dim)

        if cfg.pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
            seq_len = num_features + 1
        else:
            self.cls_token = None
            seq_len = num_features

        self.encoder = _TransformerEncoderTableOptional(
            dim=emb_dim,
            n_heads=n_heads,
            n_layers=cfg.transformer_layers,
            max_len=max(seq_len, 8),
            dropout=cfg.dropout,
            use_pos=cfg.use_pos_encoding,
        )
        if cfg.addon_module == "cnn":
            k = int(cfg.cnn_kernel_size)
            self.post_seq = nn.Sequential(
                nn.Conv1d(emb_dim, emb_dim, kernel_size=k, padding=k // 2),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
            )
        elif cfg.addon_module == "bigru":
            if emb_dim % 2 != 0:
                raise ValueError("emb_dim must be even when addon_module=bigru")
            self.post_seq = nn.GRU(
                input_size=emb_dim,
                hidden_size=emb_dim // 2,
                num_layers=int(cfg.bigru_layers),
                batch_first=True,
                bidirectional=True,
                dropout=cfg.dropout if int(cfg.bigru_layers) > 1 else 0.0,
            )
        elif cfg.addon_module == "cbam":
            self.post_seq = CBAM1d(emb_dim, reduction=16, spatial_kernel=7)
        else:
            self.post_seq = nn.Identity()
        self.pre_ln: Optional[nn.LayerNorm] = nn.LayerNorm(emb_dim) if cfg.pre_head_layernorm else None
        self.head = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden, num_classes),
        )

    def _pool(self, enc):
        if self.cfg.pooling == "cls":
            return enc[:, 0]
        if self.cfg.pooling == "max":
            return enc.max(dim=1).values
        return enc.mean(dim=1)

    def forward(self, x, mask=None):
        x = x.unsqueeze(-1)
        x = self.input_proj(x)
        if self.cls_token is not None:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)
        enc = self.encoder(x, mask)
        if self.cfg.addon_module == "cnn":
            enc = self.post_seq(enc.transpose(1, 2)).transpose(1, 2)
        elif self.cfg.addon_module == "cbam":
            enc = self.post_seq(enc.transpose(1, 2)).transpose(1, 2)
        elif self.cfg.addon_module == "bigru":
            enc, _ = self.post_seq(enc)
        else:
            enc = self.post_seq(enc)
        pooled = self._pool(enc)
        if self.pre_ln is not None:
            pooled = self.pre_ln(pooled)
        return self.head(pooled)


class CauseModelAblation(SingleTaskTransformerAblation):
    def __init__(self, num_features, emb_dim, n_heads, num_causes, cfg: SingleTaskAblationConfig):
        super().__init__(num_features, emb_dim, n_heads, hidden=512, num_classes=num_causes, cfg=cfg)


class SeverityModelAblation(SingleTaskTransformerAblation):
    def __init__(self, num_features, emb_dim, n_heads, num_severity, cfg: SingleTaskAblationConfig):
        super().__init__(num_features, emb_dim, n_heads, hidden=256, num_classes=num_severity, cfg=cfg)

