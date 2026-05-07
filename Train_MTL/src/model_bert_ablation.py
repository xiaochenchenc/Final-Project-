# src/model_bert_ablation.py
# BERT / DistilBERT 序列分类消融：与 HF Trainer 兼容（返回 SequenceClassifierOutput）

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput


@dataclass
class BertAblationConfig:
    """
    标准模块消融：
    - use_encoder: False 时只用 embedding 层（去掉自注意力堆叠）
    - pooling: cls 用首 token；mean 为 attention_mask 加权平均
    - classifier: linear | mlp（常见 head 对比）
    """

    use_encoder: bool = True
    pooling: str = "mean"  # mean | cls
    classifier: str = "mlp"  # linear | mlp
    dropout: float = 0.1

    def validate(self):
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be mean|cls, got {self.pooling}")
        if self.classifier not in ("linear", "mlp"):
            raise ValueError(f"classifier must be linear|mlp, got {self.classifier}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "BertAblationConfig":
        return BertAblationConfig(**d)


class BertForSequenceClassificationAblation(nn.Module):
    """AutoModel backbone + 可配置池化与分类头；forward 兼容 HF Trainer（可传 labels）。"""

    def __init__(self, model_name: str, num_labels: int, cfg: BertAblationConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.num_labels = num_labels
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)

        if cfg.classifier == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Dropout(cfg.dropout),
                nn.Linear(hidden, num_labels),
            )
        else:
            self.classifier = nn.Linear(hidden, num_labels)

    def _embed_only(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.encoder.embeddings(input_ids)
        return emb

    def _pool(self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.cfg.pooling == "cls":
            return hidden[:, 0]

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1e-6)
            return summed / denom
        return hidden.mean(dim=1)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids is required")

        if self.cfg.use_encoder:
            enc_in = {"input_ids": input_ids}
            if attention_mask is not None:
                enc_in["attention_mask"] = attention_mask
            if token_type_ids is not None:
                enc_in["token_type_ids"] = token_type_ids
            out = self.encoder(**enc_in)
            hidden = out.last_hidden_state
        else:
            hidden = self._embed_only(input_ids)

        pooled = self._pool(hidden, attention_mask)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
