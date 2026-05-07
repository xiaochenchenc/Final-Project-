# src/model_raw_mtl_ablation.py
# 表格多任务 MTL 消融版：与 AccidentRawMTL 相同 forward 接口 (cause_logits, severity_logits)
# 标准模块可开关，便于写论文式消融表。

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .modules import PositionalEncoding


@dataclass
class TabularMTLAblationConfig:
    """消融配置（全部有明确默认值，便于 JSON 序列化进 checkpoint）。"""

    use_pos_encoding: bool = True
    # 0：去掉 Transformer，仅 线性投影 → 池化 → 分类头（强基线）
    transformer_layers: int = 2
    # mean | max | cls（cls = 可学习 prefix token，经编码后取第一个位置）
    pooling: str = "mean"
    # 池化后、双头前是否加 LayerNorm（常见稳定技巧）
    pre_head_layernorm: bool = False
    dropout: float = 0.1

    def validate(self):
        if self.pooling not in ("mean", "max", "cls"):
            raise ValueError(f"pooling must be mean|max|cls, got {self.pooling}")
        if self.transformer_layers < 0:
            raise ValueError("transformer_layers must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "TabularMTLAblationConfig":
        return TabularMTLAblationConfig(**d)


class _TransformerEncoderTableOptional(nn.Module):
    """可选位置编码 + 可选若干层 PyTorch TransformerEncoderLayer。"""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_layers: int,
        max_len: int = 512,
        dropout: float = 0.1,
        use_pos: bool = True,
    ):
        super().__init__()
        self.use_pos = use_pos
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

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=mask)
        return x


class AccidentRawMTLAblation(nn.Module):
    """
    与 AccidentRawMTL 输出一致；通过 TabularMTLAblationConfig 控制标准模块是否启用。
    """

    def __init__(
        self,
        num_features: int,
        emb_dim: int,
        n_heads: int,
        num_causes: int,
        num_severity: int,
        cfg: TabularMTLAblationConfig,
    ):
        super().__init__()
        cfg.validate()
        self.num_features = num_features
        self.emb_dim = emb_dim
        self.cfg = cfg

        self.input_proj = nn.Linear(1, emb_dim)

        seq_len = num_features + (1 if cfg.pooling == "cls" else 0)
        self.cls_token: Optional[nn.Parameter]
        if cfg.pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        else:
            self.cls_token = None

        self.encoder = _TransformerEncoderTableOptional(
            dim=emb_dim,
            n_heads=n_heads,
            n_layers=cfg.transformer_layers,
            max_len=max(seq_len, 8),
            dropout=cfg.dropout,
            use_pos=cfg.use_pos_encoding,
        )

        self.pre_ln: Optional[nn.LayerNorm]
        if cfg.pre_head_layernorm:
            self.pre_ln = nn.LayerNorm(emb_dim)
        else:
            self.pre_ln = None

        hidden_cause = 512
        hidden_sev = 256
        d = cfg.dropout
        self.head_cause = nn.Sequential(
            nn.Linear(emb_dim, hidden_cause),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(hidden_cause, num_causes),
        )
        self.head_severity = nn.Sequential(
            nn.Linear(emb_dim, hidden_sev),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(hidden_sev, num_severity),
        )

    def _pool(self, enc: torch.Tensor) -> torch.Tensor:
        if self.cfg.pooling == "cls":
            return enc[:, 0]
        if self.cfg.pooling == "max":
            return enc.max(dim=1).values
        return enc.mean(dim=1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # x: (B, num_features)
        b = x.size(0)
        x = x.unsqueeze(-1)
        x = self.input_proj(x)  # (B, L, D)

        if self.cls_token is not None:
            cls = self.cls_token.expand(b, -1, -1)
            x = torch.cat([cls, x], dim=1)

        enc = self.encoder(x, mask)
        pooled = self._pool(enc)
        if self.pre_ln is not None:
            pooled = self.pre_ln(pooled)

        return self.head_cause(pooled), self.head_severity(pooled)
