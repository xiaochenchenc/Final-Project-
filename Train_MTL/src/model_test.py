# -*- coding: utf-8 -*-
"""
重写版：测试入口（加载已训练权重，在 test.json 上评估）
- 兼容包运行 & 文件直接运行
- 日志更清晰，支持传入自定义 checkpoint 路径
"""

import os
import sys
from typing import Tuple

# —— 既支持 python -m models.Model_test，也支持直接运行这个文件 —— #
try:
    from .DataSet import RailDataset
    from .EncoderDecoder import TransformerEncoder, Encoder
    from .utils_cnn import try_gpu, valid_Macro
except ImportError:
    # 直接运行文件时，加入项目根目录到 sys.path
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from models.DataSet import RailDataset
    from models.EncoderDecoder import TransformerEncoder, Encoder
    from models.utils_cnn import try_gpu, valid_Macro

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report


def build_model(vocab_size: int) -> torch.nn.Module:
    """
    复用你当前项目的 TransformerEncoder + Encoder 组合。
    注意：为了完全兼容你现有权重，保持原始超参/签名不变。
    """
    # 按你现有代码的初始化签名构建（不要改！）
    encoder = TransformerEncoder(
        vocab_size, 128, 128, 128, 128, 128, 8, [128], 128, 256, 128, 4, 0.1
    )
    net = Encoder(encoder, 256, 128, 62)
    return net


def load_checkpoint(net: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint 不存在：{ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(state)


def run_eval(
    data_path: str = "../Data/Data_MyType/test.json",
    emb_path: str = "../Word2Vec/word2vec_128.model",
    ckpt_path: str = "./checkpoint/net_trans_0.6737.pth",
    batch_size: int = 50,
) -> Tuple[float, float, float, float]:
    """
    在测试集上做评估，返回 (precision, recall, f1, accuracy)
    """
    device = try_gpu()
    print(f"[Eval] device = {device}")

    # 构造词表与数据集
    from Word2Vec.word2vec import EmbGensim  # 延迟导入，避免无谓开销
    print("[Eval] 载入词向量模型……")
    vocab = EmbGensim(emb_path)

    ds = RailDataset(data_path, 256, vocab)
    dl = DataLoader(ds, batch_size=batch_size)

    # 构建与加载模型
    net = build_model(len(vocab))
    load_checkpoint(net, ckpt_path, device)
    net.to(device)

    # 评估 & 打印
    precision, recall, f1, acc = valid_Macro(net, dl, device)

    # 额外给一份分类报告（便于你截图/存档）
    # 如果你觉得不需要，可注释掉
    # ——— 为了避免重复遍历 dataloader，这里简单再过一遍（test 集较小问题不大）
    y_true, y_pred = [], []
    net.eval()
    with torch.no_grad():
        for x, x_valid_len, y in dl:
            x, x_valid_len, y = x.to(device), x_valid_len.to(device), y.to(device)
            logits = net(x, x_valid_len)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
    print(classification_report(y_true, y_pred, digits=4))

    print(f"[Eval] accuracy={acc:.3f}, precision={precision:.3f}, "
          f"recall={recall:.3f}, f1={f1:.3f}")
    return precision, recall, f1, acc


if __name__ == "__main__":
    run_eval()
