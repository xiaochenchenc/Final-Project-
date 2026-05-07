# src/raw_mtl_factory.py
# 从 metadata + checkpoint 构建多任务表格 MTL（标准版或消融版）

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch.nn as nn

from .model_raw_mtl import AccidentRawMTL
from .model_raw_mtl_ablation import AccidentRawMTLAblation, TabularMTLAblationConfig


def infer_num_causes_from_state(state: Dict[str, Any], meta_num_causes: int) -> int:
    num_causes = meta_num_causes
    try:
        if isinstance(state, dict) and "head_cause.3.weight" in state:
            ck_n = state["head_cause.3.weight"].shape[0]
            if ck_n != num_causes:
                num_causes = int(ck_n)
    except Exception:
        pass
    return int(num_causes)


def build_accident_raw_mtl(
    meta: Dict[str, Any],
    checkpoint: Dict[str, Any],
    num_causes: int | None = None,
) -> Tuple[nn.Module, int]:
    """
    Returns:
        model, num_causes (possibly adjusted from checkpoint head)
    """
    state = checkpoint.get("model", checkpoint)
    nc = num_causes if num_causes is not None else int(meta["num_causes"])
    nc = infer_num_causes_from_state(state, nc)

    extra = checkpoint.get("extra") or {}
    model_type = extra.get("model_type", "AccidentRawMTL")

    emb_dim = int(extra.get("emb_dim", 128))
    n_heads = int(extra.get("n_heads", 4))
    n_layers = int(extra.get("n_layers", 2))

    if model_type == "AccidentRawMTLAblation":
        cfg_dict = extra.get("ablation") or {}
        cfg = TabularMTLAblationConfig.from_dict(cfg_dict)
        model = AccidentRawMTLAblation(
            num_features=int(meta["num_features"]),
            emb_dim=emb_dim,
            n_heads=n_heads,
            num_causes=nc,
            num_severity=int(meta["num_severity"]),
            cfg=cfg,
        )
    else:
        model = AccidentRawMTL(
            num_features=int(meta["num_features"]),
            emb_dim=emb_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            num_causes=nc,
            num_severity=int(meta["num_severity"]),
        )

    return model, nc
