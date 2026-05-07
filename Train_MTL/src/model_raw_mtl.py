# src/model_raw_mtl.py
# 基于结构化特征的 Transformer 多任务：事故致因分类 + 严重度预测
# 输入 x: (batch, num_features)，每个特征作为一维 token，线性投影后过 Transformer

import torch
import torch.nn as nn
import math

from .modules import PositionalEncoding


class TransformerEncoderTable(nn.Module):
    """表格版 Transformer 编码器：输入 (batch, seq_len, dim)，输出 (batch, seq_len, dim)"""
    def __init__(self, dim, n_heads, n_layers, max_len=256, dropout=0.1):
        super().__init__()
        self.pos = PositionalEncoding(dim, max_len)
        self.layers = nn.ModuleList([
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
        ])

    def forward(self, x, mask=None):
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=mask)
        return x


class AccidentRawMTL(nn.Module):
    """
    结构化数据 + Transformer 多任务：
    - 输入 x: (batch, num_features)，每个特征视为一个 token
    - 线性投影到 emb_dim，过 Transformer，对序列维度做 mean pooling
    - 两个头：事故致因（num_causes 类）、事故严重度（num_severity 类）
    """
    def __init__(self, num_features, emb_dim, n_heads, n_layers, num_causes, num_severity, dropout=0.1):
        super().__init__()
        self.num_features = num_features
        self.emb_dim = emb_dim
        self.input_proj = nn.Linear(1, emb_dim)  # 每个特征标量 -> emb_dim
        self.encoder = TransformerEncoderTable(emb_dim, n_heads, n_layers, max_len=512, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        hidden_cause = 512  # 致因类别多，头容量加大
        hidden_sev = 256
        self.head_cause = nn.Sequential(
            nn.Linear(emb_dim, hidden_cause),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_cause, num_causes),
        )
        self.head_severity = nn.Sequential(
            nn.Linear(emb_dim, hidden_sev),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sev, num_severity),
        )

    def forward(self, x, mask=None):
        # x: (B, num_features)
        B = x.size(0)
        x = x.unsqueeze(-1)  # (B, num_features, 1)
        x = self.input_proj(x)  # (B, num_features, emb_dim)
        enc = self.encoder(x, mask)  # (B, num_features, emb_dim)
        pooled = enc.mean(dim=1)  # (B, emb_dim)
        cause_logits = self.head_cause(pooled)
        severity_logits = self.head_severity(pooled)
        return cause_logits, severity_logits
