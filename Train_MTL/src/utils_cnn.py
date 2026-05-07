# -*- coding: utf-8 -*-
"""
重写版：CNN/GRU 组合模型使用的工具 + 训练循环
- 与 utils.py 保持风格一致，但优化器分组/日志文件名按你的 CNN/GRU 版本保留
"""

from __future__ import annotations
import random
from typing import Iterable, Tuple, List

import numpy as np
import torch
import tqdm
from torch import nn, Tensor
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


def seed_everything(seed: int = 11) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sequence_mask(x: Tensor, valid_len: Tensor, value: float = 0) -> Tensor:
    maxlen = x.size(1)
    mask = torch.arange(maxlen, device=x.device)[None, :] < valid_len[:, None]
    return torch.where(mask, x, torch.as_tensor(value, dtype=x.dtype, device=x.device))


def mask_softmax(x: Tensor, valid_lens: Tensor | None) -> Tensor:
    if valid_lens is None:
        return torch.softmax(x, dim=-1)
    shape = x.shape
    if valid_lens.dim() == 1:
        valid_lens = torch.repeat_interleave(valid_lens, shape[1])
    else:
        valid_lens = valid_lens.reshape(-1)
    x = sequence_mask(x.reshape(-1, shape[-1]), valid_lens, value=-1e6)
    return torch.softmax(x.reshape(shape), dim=-1)


def transpose_qkv(x: Tensor, num_heads: int) -> Tensor:
    x = x.reshape(x.shape[0], x.shape[1], num_heads, -1)
    x = x.permute(0, 2, 1, 3)
    return x.reshape(-1, x.shape[2], x.shape[3])


def transpose_output(x: Tensor, num_heads: int) -> Tensor:
    x = x.reshape(-1, num_heads, x.shape[1], x.shape[2])
    x = x.permute(0, 2, 1, 3)
    return x.reshape(x.shape[0], x.shape[1], -1)


def try_gpu(i: int = 0) -> torch.device:
    return torch.device(f"cuda:{i}") if torch.cuda.device_count() >= i + 1 else torch.device("cpu")


def grad_clipping(net: nn.Module, max_norm: float = 10.0) -> None:
    nn.utils.clip_grad_norm_(net.parameters(), max_norm=max_norm, norm_type=2)


def _correct_num(y_hat: Tensor, y: Tensor) -> Tuple[int, int]:
    preds = y_hat.argmax(dim=1)
    return len(y), int((preds == y).sum().item())


def Train_Model(
    net: nn.Module,
    train_data_iter: Iterable,
    valid_data_iter: Iterable,
    lr: float,
    num_epochs: int,
    device: torch.device,
) -> None:
    """
    训练主循环（CNN/GRU 版）
    - 将 embedding、gru1、gru2 分别设定不同学习率（保留你的策略）
    """
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
            nn.init.xavier_uniform_(m.weight)
        if isinstance(m, nn.GRU):
            for p_name in m._flat_weights_names:
                if "weight" in p_name:
                    nn.init.xavier_uniform_(m._parameters[p_name])

    net.apply(_init_weights)
    net.to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": net.encoder.embedding.parameters(), "lr": 0.0002},
            {"params": net.gru1.parameters(), "lr": 0.0001},
            {"params": net.gru2.parameters(), "lr": 0.0001},
            {"params": net.encoder.blks.parameters()},
        ],
        lr=lr,
    )

    criterion = nn.CrossEntropyLoss()
    best_valid_acc = 0.0

    for epoch in range(num_epochs):
        net.train()
        total_loss, total_count = 0.0, 0
        total_correct, total_seen = 0, 0

        for batch in tqdm.tqdm(train_data_iter, desc=f"[Train(CNN/GRU)] epoch {epoch+1}/{num_epochs}"):
            optimizer.zero_grad()
            x, x_valid_len, y = [t.to(device) for t in batch]
            logits = net(x, x_valid_len)
            loss = criterion(logits, y)

            loss.backward()
            grad_clipping(net, max_norm=10.0)
            optimizer.step()

            with torch.no_grad():
                n, c = _correct_num(logits, y)
                total_seen += n
                total_correct += c
                total_loss += float(loss.item()) * n
                total_count += n

        train_acc = total_correct / max(1, total_seen)
        avg_loss = total_loss / max(1, total_count)
        print(f"[Train(CNN/GRU)] epoch={epoch+1} loss={avg_loss:.5f} acc={train_acc:.5f}")

        with open("./loss_trans_cnn_gru.txt", "a", encoding="utf-8") as f:
            f.write(f"{avg_loss}\n")
        with open("./train_accuracy_trans_cnn_gru.txt", "a", encoding="utf-8") as f:
            f.write(f"{train_acc}\n")

        # —— 验证 —— #
        with torch.no_grad():
            p, r, f1, acc = valid_Macro(net, valid_data_iter, device)
            print(f"[Valid(CNN/GRU)] epoch={epoch+1} acc={acc:.5f} p={p:.5f} r={r:.5f} f1={f1:.5f}")

            if acc > best_valid_acc:
                best_valid_acc = acc
                torch.save(net.state_dict(), f"./checkpoint/net_trans_gru_{best_valid_acc:.4f}.pth")

            with open("./valid_accuracy_trans_cnn_gru.txt", "a", encoding="utf-8") as f:
                f.write(f"{acc} {p} {r} {f1}\n")

        # 学习率衰减（保持你的节奏）
        if (epoch + 1) <= 10 and (epoch + 1) % 5 == 0:
            print("[LR] decay x0.7")
            for g in optimizer.param_groups:
                g["lr"] *= 0.7
        elif (epoch + 1) > 10:
            for g in optimizer.param_groups:
                g["lr"] *= 0.9


def valid(net: nn.Module, valid_set: Iterable, device: torch.device) -> Tuple[int, int]:
    net.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, x_valid_len, y in tqdm.tqdm(valid_set, desc="[Eval(CNN/GRU)]"):
            x, x_valid_len, y = x.to(device), x_valid_len.to(device), y.to(device)
            logits = net(x, x_valid_len)
            n, c = _correct_num(logits, y)
            total += n
            correct += c
    return correct, total


def valid_Macro(net: nn.Module, valid_set: Iterable, device: torch.device) -> Tuple[float, float, float, float]:
    net.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, x_valid_len, y in tqdm.tqdm(valid_set, desc="[Eval/Macro(CNN/GRU)]"):
            x, x_valid_len, y = x.to(device), x_valid_len.to(device), y.to(device)
            logits = net(x, x_valid_len)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())

    precision = precision_score(y_true, y_pred, average="weighted")
    recall = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")
    accuracy = accuracy_score(y_true, y_pred)
    return precision, recall, f1, accuracy


class MaskedSoftmaxCELoss(nn.CrossEntropyLoss):
    def forward(self, pred: Tensor, label: Tensor, valid_len: Tensor) -> Tensor:
        weights = torch.ones_like(label)
        weights = sequence_mask(weights, valid_len)
        self.reduction = "none"
        unweighted = super().forward(pred.permute(0, 2, 1), label)
        weighted = (unweighted * weights).mean(dim=1)
        return weighted


def truncate_pad(tokens: List[int], num_steps: int, pad_id: int) -> List[int]:
    return tokens[:num_steps] if len(tokens) > num_steps else tokens + [pad_id] * (num_steps - len(tokens))
