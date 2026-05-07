# src/model.py
# MTL
import torch.nn as nn
from .modules import TransformerEncoder

class AccidentMTL(nn.Module):
    """
    多任务学习模型：共享 Transformer 编码器，两个独立输出头
    """
    def __init__(self, vocab_size, emb_dim, n_heads, n_layers, hidden_dim,
                 num_causes, num_levels, emb_matrix=None):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, emb_dim, n_heads, n_layers, emb_matrix=emb_matrix)
        self.flatten = nn.Flatten()
        feat_dim = emb_dim * 256  # 对应 num_steps
        self.head_cause = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_causes)
        )
        self.head_severity = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_levels)
        )

    def forward(self, x, mask=None):
        enc = self.encoder(x, mask)
        feat = self.flatten(enc)
        return self.head_cause(feat), self.head_severity(feat)
