# train_raw_severity_bert.py
# BERT-based Single-task training: Severity Prediction
# - Keeps the SAME training loop style / output format / early stopping logic as train_raw_severity.py
# - Reads your existing processed tabular dataset (train/val csv + metadata.json)
# - Converts tabular features into text, then fine-tunes a BERT-style model for 3-class severity
#
# Example:
#   python train_raw_severity_bert.py --data_dir Data/processed_group5 --epochs 30 --amp --early_stop_patience 5
#   python train_raw_severity_bert.py --data_dir Data/processed_group5 --epochs 10 --batch_size 8 --model_name distilbert-base-uncased

import os
import sys
import json
import argparse
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from transformers import AutoTokenizer, AutoModelForSequenceClassification


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 更可复现（略慢，但稳定）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(args) -> torch.device:
    if args.force_cpu:
        print("[WARNING] Force CPU")
        return torch.device("cpu")
    if args.device:
        return torch.device(args.device)
    if torch.cuda.is_available():
        print(f"[OK] GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda}")
        return torch.device("cuda")
    print("[WARNING] No GPU detected, using CPU")
    return torch.device("cpu")


def safe_float(x: str) -> float:
    if x is None:
        return 0.0
    s = str(x).strip()
    if s == "":
        return 0.0
    s = s.replace(",", "")
    try:
        return float(s)
    except Exception:
        return 0.0


def load_metadata(data_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"[ERROR] metadata.json not found in {data_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_processed_csv(path: str, num_features: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    processed csv format:
      cause_id,severity_id,f0,f1,...,f{num_features-1}
    returns:
      X: (N, num_features) float64
      y: (N,) int64 severity_id
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] missing split file: {path}")

    # 用 numpy 读更快
    # 注意：第一列 cause_id 我们不用；第二列 severity_id 用作标签
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 2 + num_features:
        raise ValueError(
            f"[ERROR] {path} columns mismatch. Expected >= {2+num_features}, got {data.shape[1]}"
        )

    y = data[:, 1].astype(np.int64)
    X = data[:, 2:2 + num_features].astype(np.float64)
    return X, y


@dataclass
class TabularTextConfig:
    feature_names: List[str]
    numeric_dim: int
    categorical_dim: int
    cat_encoders: Dict[str, List[str]]  # col -> list of categories, index = encoded id
    max_features_in_text: Optional[int] = None  # 可限制拼接特征数量（一般不用）


class SeverityTabularTextDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cfg: TabularTextConfig,
    ):
        self.X = X
        self.y = y
        self.cfg = cfg

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")

    def __len__(self):
        return self.X.shape[0]

    def _decode_feature(self, name: str, idx: int, value: float) -> str:
        """
        将特征转换为更“像文本”的片段：
          - 数值：保留 2 位小数
          - 类别：把 encoded id 尽量还原为原始类别字符串（如果 metadata 里有）
        """
        # 类别特征在后面 categorical_dim 部分
        if idx >= self.cfg.numeric_dim:
            # categorical
            col = name
            cid = int(round(value))
            choices = self.cfg.cat_encoders.get(col)
            if choices and 0 <= cid < len(choices):
                cat = choices[cid]
            else:
                cat = str(cid)
            cat = str(cat).strip()
            if cat == "":
                cat = "__empty__"
            return f"{col}={cat}"
        else:
            # numeric
            return f"{name}={value:.2f}"

    def _row_to_text(self, row: np.ndarray) -> str:
        parts = []
        total = row.shape[0]
        limit = self.cfg.max_features_in_text or total
        limit = min(limit, total)

        for i in range(limit):
            name = self.cfg.feature_names[i] if i < len(self.cfg.feature_names) else f"f{i}"
            parts.append(self._decode_feature(name, i, float(row[i])))

        # 用分号更利于 tokenizer
        return "; ".join(parts)

    def __getitem__(self, idx: int):
        text = self._row_to_text(self.X[idx])
        label = int(self.y[idx])
        return {"text": text, "label": label}


class Collator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc


def train_one_epoch(model, loader, opt, device, criterion, amp: bool = False, scaler=None):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc="Training(severity_bert)", leave=False)

    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        opt.zero_grad(set_to_none=True)

        if amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                out = model(**batch)
                logits = out.logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(**batch)
            logits = out.logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        n += bs
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, num_severity: int, export_cm: bool = False):
    model.eval()
    preds, true = [], []
    pbar = tqdm(loader, desc="Evaluating(severity_bert)", leave=False)

    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        out = model(**batch)
        logits = out.logits
        pred = logits.argmax(1).detach().cpu().tolist()

        preds.extend(pred)
        true.extend(labels.detach().cpu().tolist())

    acc = accuracy_score(true, preds)
    p, r, f1, _ = precision_recall_fscore_support(true, preds, average="weighted", zero_division=0)
    out = {"acc": acc, "f1": f1, "precision": p, "recall": r}

    if export_cm:
        cm = confusion_matrix(true, preds, labels=list(range(num_severity)))
        out["confusion_matrix"] = cm

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Data/processed")
    parser.add_argument("--batch_size", type=int, default=16)  # BERT 更吃显存，默认调小
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-5)  # BERT 微调常用更小学习率

    # ✅ BERT/Tokenizer配置
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max_length", type=int, default=128)

    parser.add_argument("--save", type=str, default="checkpoints/severity_bert.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--export_cm", action="store_true", help="Print confusion matrix each epoch")

    # ✅ 早停（保持一致）
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop if monitored metric doesn't improve for N epochs (0=disable)",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="acc",
        choices=["acc", "f1"],
        help="Metric to monitor for early stop + best checkpoint",
    )

    # ✅ 可选类别权重
    parser.add_argument("--use_class_weight", action="store_true", help="Use balanced class weights for severity loss")

    # ✅ AMP
    parser.add_argument("--amp", action="store_true", help="Use mixed precision training (CUDA only)")

    # ✅ seed
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    device = pick_device(args)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"       VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # Load metadata and processed csv
    print("\n[INFO] Loading dataset (processed csv + metadata.json)...")
    meta = load_metadata(args.data_dir)
    num_features = int(meta["num_features"])
    num_severity = int(meta.get("num_severity", 3))

    feature_names = meta.get("feature_names", [f"f{i}" for i in range(num_features)])
    numeric_dim = int(meta.get("numeric_dim", num_features))
    categorical_dim = int(meta.get("categorical_dim", 0))
    raw_cat_enc = meta.get("cat_encoders", {})

    # cat_encoders 里我们期望是 col -> list(categories)
    cat_encoders: Dict[str, List[str]] = {}
    if isinstance(raw_cat_enc, dict):
        for k, v in raw_cat_enc.items():
            if isinstance(v, list):
                cat_encoders[str(k)] = [str(x) for x in v]

    train_csv = os.path.join(args.data_dir, "train.csv")
    val_csv = os.path.join(args.data_dir, "val.csv")

    X_train, y_train = read_processed_csv(train_csv, num_features=num_features)
    X_val, y_val = read_processed_csv(val_csv, num_features=num_features)

    print(f"       Train: {len(y_train)} | Val: {len(y_val)}")
    print(f"       num_features={num_features} | num_severity={num_severity}")
    print(f"       Model={args.model_name}")

    cfg = TabularTextConfig(
        feature_names=feature_names,
        numeric_dim=numeric_dim,
        categorical_dim=categorical_dim,
        cat_encoders=cat_encoders,
        max_features_in_text=None,
    )

    train_ds = SeverityTabularTextDataset(X_train, y_train, cfg)
    val_ds = SeverityTabularTextDataset(X_val, y_val, cfg)

    # Tokenizer + Model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_severity,
    ).to(device)

    # Loss (optional class weights)
    sev_weights = None
    if args.use_class_weight:
        classes = np.unique(y_train)
        w = compute_class_weight("balanced", classes=classes, y=y_train)
        sev_weights = torch.ones(num_severity, dtype=torch.float32)
        for i, c in enumerate(classes):
            sev_weights[int(c)] = float(w[i])
        sev_weights = sev_weights.to(device)
        print("       [INFO] Using balanced class weights for severity:", sev_weights.detach().cpu().numpy().tolist())

    criterion = torch.nn.CrossEntropyLoss(weight=sev_weights)

    # Optimizer + scheduler（保持你原来风格：plateau 降 lr）
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=False,
    )

    collator = Collator(tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collator)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    print(
        f"\n[INFO] Start training severity-only (BERT) "
        f"(epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, monitor={args.monitor}, max_length={args.max_length})"
    )
    print("=" * 90)

    best = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device, criterion, amp=args.amp, scaler=scaler)
        metrics = evaluate(model, val_loader, device, num_severity=num_severity, export_cm=args.export_cm)

        monitor_val = float(metrics[args.monitor])
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss={loss:.4f} | "
            f"Val Acc={metrics['acc']:.4f} F1={metrics['f1']:.4f} | "
            f"LR={opt.param_groups[0]['lr']:.6g}"
        )

        if args.export_cm and "confusion_matrix" in metrics:
            print("Confusion matrix (rows=true, cols=pred):")
            print(metrics["confusion_matrix"])

        scheduler.step(monitor_val)

        # Save best
        if monitor_val > best + 1e-6:
            best = monitor_val
            best_epoch = epoch
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            torch.save(
                {
                    "model_name": args.model_name,
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "args": vars(args),
                },
                args.save,
            )
            print(f"  [SAVED] Best severity(BERT) model -> {args.save} (best {args.monitor}={best:.4f})")
        else:
            epochs_no_improve += 1

        # Early stop
        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"[EARLY STOP] No {args.monitor} improvement for {epochs_no_improve} epochs "
                f"(best={best:.4f} at epoch {best_epoch})."
            )
            break

    print("=" * 90)
    print(
        f"[DONE] Severity(BERT) training finished. Best checkpoint: {args.save} "
        f"(best {args.monitor}={best:.4f} at epoch {best_epoch})"
    )


if __name__ == "__main__":
    main()