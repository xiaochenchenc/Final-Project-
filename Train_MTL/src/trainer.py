import torch
from torch import nn
from typing import Iterable


def train_mtl(
    model: nn.Module,
    train_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: str,
    epochs: int = 20,
) -> None:
    """
    多任务训练主循环

    Args:
        model: AccidentMTL 模型
        train_loader: DataLoader(AccidentDataset)
        optimizer: 优化器
        device: "cuda" 或 "cpu"
        epochs: 训练轮数
    """
    model.to(device)
    criterion_cause = nn.CrossEntropyLoss()
    criterion_severity = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_batches = 0

        for batch in train_loader:
            # batch: (token_ids, valid_len, cause_label, severity_label)
            token_ids, _, cause_label, severity_label = batch
            token_ids = token_ids.to(device)
            cause_label = cause_label.to(device)
            severity_label = severity_label.to(device)

            optimizer.zero_grad()

            cause_logits, severity_logits = model(token_ids)

            loss_cause = criterion_cause(cause_logits, cause_label)
            loss_severity = criterion_severity(severity_logits, severity_label)
            loss = loss_cause + loss_severity

            loss.backward()
            optimizer.step()

            batch_size = token_ids.size(0)
            running_loss += loss.item() * batch_size
            total_batches += batch_size

        avg_loss = running_loss / max(1, total_batches)
        print(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

# src/trainer.py
# 训练框架
