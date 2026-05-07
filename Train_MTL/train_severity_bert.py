import os
import json
import argparse
import random
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import Dataset

from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_metadata(data_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"[ERROR] metadata.json not found in {data_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_csv(data_dir: str, split: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] split csv not found: {path}")
    return pd.read_csv(path)


def build_text_from_row(row, feature_names, numeric_dim, categorical_dim, cat_encoders):
    parts = []

    for i in range(numeric_dim):
        fname = feature_names[i] if i < len(feature_names) else f"num_{i}"
        v = row.get(f"f{i}", 0)
        try:
            v = float(v)
        except Exception:
            v = 0.0
        parts.append(f"{fname}={v:.4f}")

    for j in range(categorical_dim):
        idx = numeric_dim + j
        fname = feature_names[idx] if idx < len(feature_names) else f"cat_{j}"
        raw_id = row.get(f"f{idx}", 0)
        try:
            cid = int(float(raw_id))
        except Exception:
            cid = 0

        vocab = cat_encoders.get(fname)
        if isinstance(vocab, list) and 0 <= cid < len(vocab):
            cat_val = vocab[cid]
        else:
            cat_val = str(cid)

        parts.append(f"{fname}={cat_val}")

    return "; ".join(parts)


class TabTextDataset(Dataset):
    def __init__(self, df, label_col, tokenizer, metadata, max_length=256):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.feature_names = metadata.get("feature_names", [])
        self.numeric_dim = int(metadata.get("numeric_dim", 0))
        self.categorical_dim = int(metadata.get("categorical_dim", 0))
        self.cat_encoders = metadata.get("cat_encoders", {}) or {}

        if self.label_col not in self.df.columns:
            raise ValueError(f"[ERROR] label column '{self.label_col}' not in dataframe")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = build_text_from_row(
            row=row,
            feature_names=self.feature_names,
            numeric_dim=self.numeric_dim,
            categorical_dim=self.categorical_dim,
            cat_encoders=self.cat_encoders,
        )
        y = int(row[self.label_col])
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        enc["labels"] = y
        return enc


@dataclass
class MetricsConfig:
    num_labels: int
    topk: List[int]


def make_compute_metrics(cfg: MetricsConfig):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        preds = probs.argmax(axis=1)

        acc = accuracy_score(labels, preds)
        f1w = f1_score(labels, preds, average="weighted", zero_division=0)
        f1m = f1_score(labels, preds, average="macro", zero_division=0)

        out = {"acc": acc, "f1_weighted": f1w, "f1_macro": f1m}
        for k in cfg.topk:
            if k >= 2 and k <= cfg.num_labels:
                try:
                    out[f"top{k}_acc"] = float(
                        top_k_accuracy_score(labels, probs, k=k, labels=list(range(cfg.num_labels)))
                    )
                except Exception:
                    out[f"top{k}_acc"] = None
        return out

    return compute_metrics


def build_severity_class_weights(df_train: pd.DataFrame, num_severity: int) -> torch.Tensor:
    """Balanced weights for CrossEntropyLoss; missing classes in train get weight 1.0."""
    y = df_train["severity_id"].to_numpy()
    classes = np.unique(y)
    w = compute_class_weight("balanced", classes=classes, y=y)
    weight = torch.ones(num_severity, dtype=torch.float32)
    for i, c in enumerate(classes):
        weight[int(c)] = float(w[i])
    return weight


class WeightedTrainer(Trainer):
    """Optional per-class CE weights (for imbalanced severity labels)."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            w = self.class_weights.to(device=logits.device, dtype=torch.float32)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=w)
        else:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="Data/processed_group5")
    ap.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    ap.add_argument("--max_length", type=int, default=256)

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--early_stop_patience", type=int, default=3)

    ap.add_argument(
        "--no_class_weight",
        action="store_true",
        help="Disable balanced class weights in CE loss (default: weights enabled)",
    )
    ap.add_argument(
        "--monitor",
        type=str,
        default="f1_macro",
        choices=["f1_macro", "f1_weighted", "acc"],
        help="Metric for best checkpoint + early stopping (imbalanced data: prefer f1_macro)",
    )

    ap.add_argument("--out_dir", type=str, default="checkpoints_bert/severity")
    args = ap.parse_args()

    set_seed(args.seed)

    metadata = load_metadata(args.data_dir)
    num_severity = int(metadata.get("num_severity", 0))
    if num_severity <= 1:
        # 你的数据里一般是 3 类 severity
        num_severity = 3

    print(f"[INFO] Severity task | num_severity={num_severity} | data_dir={args.data_dir}")
    print(f"[INFO] Model={args.model_name}")
    print(f"[INFO] class_weight={not args.no_class_weight} | monitor={args.monitor}")

    df_train = load_split_csv(args.data_dir, "train")
    df_val = load_split_csv(args.data_dir, "val")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = TabTextDataset(df_train, label_col="severity_id", tokenizer=tokenizer, metadata=metadata, max_length=args.max_length)
    val_ds = TabTextDataset(df_val, label_col="severity_id", tokenizer=tokenizer, metadata=metadata, max_length=args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_severity)

    class_weights = None
    if not args.no_class_weight:
        class_weights = build_severity_class_weights(df_train, num_severity)
        print("[INFO] CE class weights (balanced):", class_weights.detach().cpu().numpy().tolist())

    training_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=args.monitor,
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        fp16=args.fp16,
        report_to="none",
    )

    compute_metrics = make_compute_metrics(MetricsConfig(num_labels=num_severity, topk=[2, 3]))

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience)],
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("[VAL]", metrics)

    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"[SAVED] best model -> {args.out_dir}")


if __name__ == "__main__":
    main()