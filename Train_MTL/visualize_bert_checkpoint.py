import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


def load_metadata(data_dir: str) -> Dict[str, Any]:
    path = os.path.join(data_dir, "metadata.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_df(data_dir: str, split: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f"{split}.csv")
    return pd.read_csv(path)


def pick_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TabularTextConfig:
    feature_names: List[str]
    numeric_dim: int
    categorical_dim: int
    cat_encoders: Dict[str, List[str]]


def build_text_from_row(
    row: pd.Series,
    cfg: TabularTextConfig,
    num_features: int,
) -> str:
    parts: List[str] = []

    # numeric
    for i in range(min(cfg.numeric_dim, num_features)):
        fname = cfg.feature_names[i] if i < len(cfg.feature_names) else f"f{i}"
        v = row.get(f"f{i}", 0)
        try:
            v = float(v)
        except Exception:
            v = 0.0
        parts.append(f"{fname}={v:.4f}")

    # categorical
    for j in range(cfg.categorical_dim):
        idx = cfg.numeric_dim + j
        if idx >= num_features:
            break
        fname = cfg.feature_names[idx] if idx < len(cfg.feature_names) else f"f{idx}"
        raw_id = row.get(f"f{idx}", 0)
        try:
            cid = int(float(raw_id))
        except Exception:
            cid = 0
        vocab = cfg.cat_encoders.get(fname)
        if isinstance(vocab, list) and 0 <= cid < len(vocab):
            cat_val = str(vocab[cid]).strip() or "__empty__"
        else:
            cat_val = str(cid)
        parts.append(f"{fname}={cat_val}")

    # any remaining features (if metadata numeric/cat dims don't cover all)
    covered = cfg.numeric_dim + cfg.categorical_dim
    for i in range(covered, num_features):
        fname = cfg.feature_names[i] if i < len(cfg.feature_names) else f"f{i}"
        v = row.get(f"f{i}", 0)
        parts.append(f"{fname}={v}")

    return "; ".join(parts)


class TabTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_col: str, cfg: TabularTextConfig):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.cfg = cfg
        self.num_features = sum(1 for c in self.df.columns if str(c).startswith("f"))
        if self.label_col not in self.df.columns:
            raise ValueError(f"label_col '{label_col}' not found in dataframe")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        text = build_text_from_row(row=row, cfg=self.cfg, num_features=self.num_features)
        y = int(row[self.label_col])
        return {"text": text, "label": y}


def collate_fn(tokenizer, max_length: int):
    def _fn(batch: List[Dict[str, Any]]):
        texts = [x["text"] for x in batch]
        labels = torch.tensor([int(x["label"]) for x in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return _fn


@torch.no_grad()
def predict(model, loader, device: torch.device):
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[List[float]] = []

    for batch in tqdm(loader, desc="Predict", leave=False):
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        preds = probs.argmax(axis=1)

        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.tolist())
        y_prob.extend(probs.tolist())

    return y_true, y_pred, y_prob


def save_confusion_matrix_png(cm: np.ndarray, labels: List[str], out_path: str, title: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(max(6, 0.6 * len(labels)), max(5, 0.5 * len(labels))))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_distribution_png(y_true: List[int], y_pred: List[int], labels: List[str], out_path: str, title: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    true_counts = pd.Series(y_true).value_counts().sort_index()
    pred_counts = pd.Series(y_pred).value_counts().sort_index()

    idx = list(range(len(labels)))
    t = [int(true_counts.get(i, 0)) for i in idx]
    p = [int(pred_counts.get(i, 0)) for i in idx]

    x = np.arange(len(labels))
    w = 0.45
    plt.figure(figsize=(max(7, 0.5 * len(labels)), 4))
    plt.bar(x - w / 2, t, width=w, label="true")
    plt.bar(x + w / 2, p, width=w, label="pred")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _needs_ascii_fallback(labels: List[str]) -> bool:
    try:
        return any(any(ord(ch) > 127 for ch in str(s)) for s in labels)
    except Exception:
        return True


def main():
    ap = argparse.ArgumentParser(description="Visualize HF BERT checkpoints on processed tabular dataset")
    ap.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="HuggingFace checkpoint dir, e.g. checkpoints_bert/cause/checkpoint-13243",
    )
    ap.add_argument("--task", type=str, required=True, choices=["cause", "severity"])
    ap.add_argument("--data_dir", type=str, default="Data/processed_group5")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="results/vis")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument(
        "--limit_samples",
        type=int,
        default=None,
        help="Debug: only run first N samples of the split",
    )
    args = ap.parse_args()

    device = pick_device(args.device)
    meta = load_metadata(args.data_dir)
    df = load_split_df(args.data_dir, args.split)
    if args.limit_samples is not None and args.limit_samples > 0:
        df = df.head(int(args.limit_samples)).copy()

    label_col = "cause_id" if args.task == "cause" else "severity_id"
    num_labels = int(meta.get("num_causes" if args.task == "cause" else "num_severity", 0))
    if num_labels <= 1:
        # fallback for severity
        num_labels = 3 if args.task == "severity" else num_labels

    cfg = TabularTextConfig(
        feature_names=meta.get("feature_names", []),
        numeric_dim=int(meta.get("numeric_dim", 0)),
        categorical_dim=int(meta.get("categorical_dim", 0)),
        cat_encoders=meta.get("cat_encoders", {}) or {},
    )

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[INFO] device={device} | task={args.task} | split={args.split} | n={len(df)}", flush=True)
    print(f"[INFO] checkpoint_dir={args.checkpoint_dir}", flush=True)

    # HF checkpoint already contains config/tokenizer files; fallback to base if needed
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint_dir).to(device)

    # prefer model config num_labels if present
    try:
        num_labels = int(getattr(model.config, "num_labels", num_labels))
    except Exception:
        pass

    ds = TabTextDataset(df, label_col=label_col, cfg=cfg)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn(tokenizer, args.max_length),
    )

    y_true, y_pred, y_prob = predict(model, loader, device)

    acc = accuracy_score(y_true, y_pred)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_labels)))

    # labels
    if args.task == "severity":
        label_names = meta.get("severity_labels", ["低", "中", "高"])
        if not isinstance(label_names, list) or len(label_names) != num_labels:
            label_names = [str(i) for i in range(num_labels)]
    else:
        label_names = [str(i) for i in range(num_labels)]

    # plotting labels: avoid missing CJK glyphs on some Windows fonts
    if _needs_ascii_fallback(label_names):
        if args.task == "severity" and num_labels == 3:
            plot_labels = ["low", "mid", "high"]
        else:
            plot_labels = [str(i) for i in range(num_labels)]
    else:
        plot_labels = label_names

    # output
    out_base = os.path.join(args.out_dir, f"{args.task}_{args.split}")

    # metrics json
    metrics = {
        "checkpoint_dir": args.checkpoint_dir,
        "task": args.task,
        "split": args.split,
        "num_labels": num_labels,
        "acc": float(acc),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f1w),
        "f1_macro": float(f1m),
    }
    with open(out_base + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # report txt
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    with open(out_base + "_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # predictions csv
    probs = np.array(y_prob, dtype=np.float32)
    topk = min(args.topk, num_labels)
    topk_idx = np.argsort(-probs, axis=1)[:, :topk]
    rows = []
    for i in range(len(y_true)):
        pred = int(y_pred[i])
        rows.append(
            {
                "index": i,
                "true": int(y_true[i]),
                "pred": pred,
                "pred_label": label_names[pred] if 0 <= pred < len(label_names) else str(pred),
                "pred_prob": float(probs[i, pred]),
                "pred_topk": " ".join([str(int(x)) for x in topk_idx[i].tolist()]),
            }
        )
    pd.DataFrame(rows).to_csv(out_base + "_preds.csv", index=False, encoding="utf-8-sig")

    # plots
    save_confusion_matrix_png(
        cm=cm,
        labels=plot_labels,
        out_path=out_base + "_confusion_matrix.png",
        title=f"{args.task} | {args.split} | acc={acc:.4f} f1_macro={f1m:.4f}",
    )
    save_distribution_png(
        y_true=y_true,
        y_pred=y_pred,
        labels=plot_labels,
        out_path=out_base + "_distribution.png",
        title=f"{args.task} | {args.split} | true vs pred distribution",
    )

    print("[DONE]")
    print("metrics:", out_base + "_metrics.json")
    print("report :", out_base + "_classification_report.txt")
    print("preds  :", out_base + "_preds.csv")
    print("cm png :", out_base + "_confusion_matrix.png")
    print("dist   :", out_base + "_distribution.png")


if __name__ == "__main__":
    main()

