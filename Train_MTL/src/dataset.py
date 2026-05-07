# src/dataset.py
# 数据加载
import json
import torch
from torch.utils.data import Dataset

class AccidentDataset(Dataset):
    """
    自定义数据集类：读取 JSON 格式的文本与多任务标签
    """
    def __init__(self, path, vocab, max_len=256):
        self.samples = [json.loads(line) for line in open(path, encoding='utf-8')]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        tokens = item["text"].split()
        token_ids = [self.vocab.get(t, self.vocab["<unk>"]) for t in tokens][:self.max_len]

        pad_len = self.max_len - len(token_ids)
        token_ids += [self.vocab["<pad>"]] * pad_len

        valid_len = len(tokens)
        cause_label = item["cause_label"]
        severity_label = item["severity_label"]

        return (
            torch.tensor(token_ids),
            torch.tensor(valid_len),
            torch.tensor(cause_label),
            torch.tensor(severity_label)
        )
