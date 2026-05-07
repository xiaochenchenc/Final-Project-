import torch
from torch import nn

class MultiTaskEncoder(nn.Module):
    def __init__(self, encoder, hidden_dim, num_classes_a, num_classes_b):
        super().__init__()
        self.encoder = encoder
        self.flatten = nn.Flatten(start_dim=1)
        # 任务A（事故原因）
        self.fc_cause = nn.Linear(hidden_dim * 256, num_classes_a)
        # 任务B（事故严重度）
        self.fc_severity = nn.Linear(hidden_dim * 256, num_classes_b)

    def forward(self, x, valid_len):
        out = self.encoder(x, valid_len)
        out = self.flatten(out)
        out_a = self.fc_cause(out)
        out_b = self.fc_severity(out)
        return out_a, out_b
