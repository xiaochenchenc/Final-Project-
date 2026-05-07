# src/dataset_raw.py
# 读取 Data/processed 下的 CSV，返回 (feature_seq, cause_id, severity_id)
# 每条样本的 feature_seq 为 (num_features,) 归一化后的向量，模型端再展成 (seq_len, emb_dim)

import json
import os
import torch
from torch.utils.data import Dataset
import numpy as np


class AccidentRawDataset(Dataset):
    """
    从 Data/processed/{train,val,test}.csv 读取；
    特征已为数值，按 metadata 的 mean/std 归一化。
    返回: (x, cause_id, severity_id)，x.shape = (num_features,)
    """
    def __init__(self, split, processed_dir="Data/processed"):
        self.processed_dir = processed_dir
        self.split = split  # "train" | "val" | "test"
        path = os.path.join(processed_dir, f"{split}.csv")
        meta_path = os.path.join(processed_dir, "metadata.json")

        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.mean = np.array(self.meta["mean"], dtype=np.float32)
        self.std = np.array(self.meta["std"], dtype=np.float32)
        self.num_features = self.meta["num_features"]

        self.samples = []
        with open(path, encoding="utf-8-sig") as f:
            lines = f.readlines()
        for line in lines[1:]:
            parts = line.strip().split(",")
            if len(parts) < 2 + self.num_features:
                continue
            cause_id = int(parts[0])
            severity_id = int(parts[1])
            feats = np.array([float(x) for x in parts[2 : 2 + self.num_features]], dtype=np.float32)
            feats = (feats - self.mean) / self.std
            self.samples.append((feats, cause_id, severity_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feats, cause_id, severity_id = self.samples[idx]
        x = torch.from_numpy(feats)
        return x, torch.tensor(cause_id, dtype=torch.long), torch.tensor(severity_id, dtype=torch.long)

    @property
    def num_causes(self):
        return self.meta["num_causes"]

    @property
    def num_severity(self):
        return self.meta["num_severity"]
