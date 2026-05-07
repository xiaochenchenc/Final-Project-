import os
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def pick_device(device_arg: str = None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TabularTextConfig:
    feature_names: List[str]
    numeric_dim: int
    cat_encoders: Dict[str, List[str]]


def load_metadata(data_dir: str) -> Dict[str, Any]:
    path = os.path.join(data_dir, "metadata.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split(data_dir: str, split: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f"{split}.csv")
    return pd.read_csv(path)


class SeverityTabularTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: TabularTextConfig):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg

    def __len__(self):
        return len(self.df)

    def _decode_feature(self, name: str, idx: int, value: float) -> str:
        if idx >= self.cfg.numeric_dim:
            cid = int(round(float(value)))
            vocab = self.cfg.cat_encoders.get(name)
            if isinstance(vocab, list) and 0 <= cid < len(vocab):
                cat = str(vocab[cid]).strip() or "__empty__"
            else:
                cat = str(cid)
            return f"{name}={cat}"
        return f"{name}={float(value):.2f}"

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        parts = []
        num_features = sum(1 for c in self.df.columns if c.startswith("f"))
        for i in range(num_features):
            name = self.cfg.feature_names[i] if i < len(self.cfg.feature_names) else f"f{i}"
            parts.append(self._decode_feature(name, i, row[f"f{i}"]))
        return {"text": "; ".join(parts), "label": int(row["severity_id"])}


class Collator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        texts = [x["text"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.tolist())
        y_prob.extend(probs.tolist())

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        "acc": acc,
        "precision": p,
        "recall": r,
        "f1": f1,
        "cm": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def main():
    parser = argparse.ArgumentParser(description="Run inference/eval for severity BERT .pt checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt saved by train_raw_severity_bert.py")
    parser.add_argument("--data_dir", type=str, default="Data/processed_group5")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None, help="Optional output csv for per-sample predictions")
    args = parser.parse_args()

    device = pick_device(args.device)
    meta = load_metadata(args.data_dir)
    df = load_split(args.data_dir, args.split)

    ck = torch.load(args.checkpoint, map_location=device)
    model_name = ck.get("model_name", "distilbert-base-uncased")
    num_severity = int(meta.get("num_severity", 3))
    feature_names = meta.get("feature_names", [])
    numeric_dim = int(meta.get("numeric_dim", len([c for c in df.columns if c.startswith("f")])))
    cat_encoders = meta.get("cat_encoders", {}) or {}

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_severity).to(device)
    model.load_state_dict(ck["model"])

    cfg = TabularTextConfig(
        feature_names=feature_names,
        numeric_dim=numeric_dim,
        cat_encoders=cat_encoders,
    )
    ds = SeverityTabularTextDataset(df, cfg)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=Collator(tokenizer, args.max_length))

    metrics = run_eval(model, loader, device)
    print(f"[INFO] checkpoint={args.checkpoint}")
    print(f"[INFO] split={args.split} size={len(ds)}")
    print(f"[METRIC] Acc={metrics['acc']:.4f} Precision={metrics['precision']:.4f} Recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    print("[CM] rows=true cols=pred")
    print(metrics["cm"])

    if args.out_csv:
        out = pd.DataFrame(
            {
                "true": metrics["y_true"],
                "pred": metrics["y_pred"],
                "prob_0": [p[0] for p in metrics["y_prob"]],
                "prob_1": [p[1] for p in metrics["y_prob"]],
                "prob_2": [p[2] for p in metrics["y_prob"]],
            }
        )
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        out.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        print(f"[SAVED] {args.out_csv}")


if __name__ == "__main__":
    main()
