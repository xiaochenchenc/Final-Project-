# train_raw_cause_bert.py
# Single-task training: Cause classification with BERT on tabular-as-text
# 与 train_raw_severity_bert.py 结构对齐；训练结束后在 test 上评估并打印一行 [TEST]
#
# 效果要点：数值列与 AccidentRawDataset 一样 z-score；类别列保持整数 id 再转文本。
# 长特征串需足够 max_length；致因不平衡建议 --use_class_weight 且 --monitor f1_macro。

import os
import json
import argparse
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(args) -> torch.device:
    if args.force_cpu:
        print("[WARNING] Force CPU", flush=True)
        return torch.device("cpu")
    if args.device:
        return torch.device(args.device)
    if torch.cuda.is_available():
        print(f"[OK] GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda}", flush=True)
        return torch.device("cuda")
    print("[WARNING] No GPU detected, using CPU", flush=True)
    return torch.device("cpu")


def load_metadata(data_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"[ERROR] metadata.json not found in {data_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_X_for_bert(X: np.ndarray, meta: Dict[str, Any], numeric_dim: int) -> np.ndarray:
    """
    数值列做 z-score（与 AccidentRawDataset 对数值量纲一致）；类别列保持整数 id，供 cat_encoders 反查。
    若对类别列也 z-score，round 后不再是合法类别下标，文本会错。
    """
    mean = np.asarray(meta["mean"], dtype=np.float32)
    std = np.maximum(np.asarray(meta["std"], dtype=np.float32), 1e-6)
    if mean.shape[0] < X.shape[1]:
        raise ValueError(f"metadata mean len {mean.shape[0]} < num features {X.shape[1]}")
    out = X.astype(np.float32).copy()
    nd = max(0, min(int(numeric_dim), out.shape[1]))
    if nd > 0:
        out[:, :nd] = (out[:, :nd] - mean[:nd]) / std[:nd]
    return out


def read_processed_csv(path: str, num_features: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    processed csv format:
      cause_id,severity_id,f0,f1,...,f{num_features-1}
    returns:
      X: (N, num_features)
      y: (N,) cause_id
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] missing split file: {path}")

    df = pd.read_csv(path)
    expected_cols = ["cause_id", "severity_id"] + [f"f{i}" for i in range(num_features)]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"[ERROR] {path} missing columns: {missing[:10]}")

    X = df[[f"f{i}" for i in range(num_features)]].to_numpy(dtype=np.float32)
    y = df["cause_id"].to_numpy(dtype=np.int64)
    return X, y


@dataclass
class TabularTextConfig:
    feature_names: List[str]
    numeric_dim: int
    categorical_dim: int
    cat_encoders: Dict[str, List[str]]
    max_features_in_text: Optional[int] = None


class CauseTabularTextDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, cfg: TabularTextConfig):
        self.X = X
        self.y = y
        self.cfg = cfg
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")

    def __len__(self):
        return self.X.shape[0]

    def _decode_feature(self, name: str, idx: int, value: float) -> str:
        if idx >= self.cfg.numeric_dim:
            cid = int(round(float(value)))
            choices = self.cfg.cat_encoders.get(name)
            if choices and 0 <= cid < len(choices):
                cat = choices[cid]
            else:
                cat = str(cid)
            cat = str(cat).strip() if str(cat).strip() != "" else "__empty__"
            return f"{name}={cat}"
        else:
            return f"{name}={float(value):.4f}"

    def _row_to_text(self, row: np.ndarray) -> str:
        parts = []
        total = row.shape[0]
        limit = self.cfg.max_features_in_text or total
        limit = min(limit, total)

        for i in range(limit):
            name = self.cfg.feature_names[i] if i < len(self.cfg.feature_names) else f"f{i}"
            parts.append(self._decode_feature(name, i, row[i]))

        return "; ".join(parts)

    def __getitem__(self, idx: int):
        return {
            "text": self._row_to_text(self.X[idx]),
            "label": int(self.y[idx]),
        }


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


def train_one_epoch(model, loader, opt, device, criterion, amp: bool = False, scaler=None, scheduler=None):
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        opt.zero_grad(set_to_none=True)

        if amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                outputs = model(**batch)
                logits = outputs.logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            outputs = model(**batch)
            logits = outputs.logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if scheduler is not None:
            scheduler.step()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model, loader, device, num_causes: int, export_cm: bool = False):
    model.eval()
    preds, true = [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        outputs = model(**batch)
        logits = outputs.logits
        pred = logits.argmax(dim=1).detach().cpu().tolist()

        preds.extend(pred)
        true.extend(labels.detach().cpu().tolist())

    acc = accuracy_score(true, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, preds, average="weighted", zero_division=0
    )

    f1m = f1_score(true, preds, average="macro", zero_division=0)

    out = {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_macro": f1m,
    }

    if export_cm:
        out["confusion_matrix"] = confusion_matrix(true, preds, labels=list(range(num_causes)))

    return out


def _eval_test_if_available(
    *,
    args,
    device,
    model,
    meta: Dict[str, Any],
    numeric_dim: int,
    num_features: int,
    num_labels: int,
    cfg: TabularTextConfig,
    collator,
    DatasetCls,
    label_name: str,
):
    test_csv = os.path.join(args.data_dir, "test.csv")
    if not (os.path.isfile(args.save) and os.path.isfile(test_csv)):
        return
    print("\n[INFO] Loading best weights and evaluating on test.csv ...", flush=True)
    ck = torch.load(args.save, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.to(device)
    X_test, y_test = read_processed_csv(test_csv, num_features=num_features)
    if not args.no_normalize:
        X_test = prepare_X_for_bert(X_test, meta, numeric_dim=numeric_dim)
    test_ds = DatasetCls(X_test, y_test, cfg)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    test_m = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        num_causes=num_labels,
        export_cm=False,
    )
    print(
        f"[TEST] {label_name} | Acc={test_m['acc']:.4f} | Precision={test_m['precision']:.4f} | "
        f"Recall={test_m['recall']:.4f} | F1_w={test_m['f1']:.4f} | F1_macro={test_m['f1_macro']:.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Data/processed")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)

    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument(
        "--max_length",
        type=int,
        default=256,
        help="序列截断长度；特征多时建议 256~512（显存允许）",
    )

    parser.add_argument(
        "--no_normalize",
        action="store_true",
        help="禁用 metadata z-score（默认与 AccidentRawDataset 一致，强烈建议不要关）",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.06,
        help="线性 warmup 占总更新步数比例（与 get_linear_schedule_with_warmup 一致）",
    )

    parser.add_argument("--save", type=str, default="checkpoints/cause_bert.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--export_cm", action="store_true")

    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=5,
        help="Stop if monitored metric doesn't improve for N epochs (0=disable)",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="f1_macro",
        choices=["acc", "f1", "f1_macro"],
        help="早停与保存最佳：f1=weighted；不平衡致因建议 f1_macro",
    )

    parser.add_argument("--use_class_weight", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_train_rows",
        type=int,
        default=0,
        help="仅用于快速试跑：>0 时只用 train 前 N 行（0 表示全量）",
    )
    parser.add_argument(
        "--max_val_rows",
        type=int,
        default=0,
        help="仅用于快速试跑：>0 时只用 val 前 N 行（0 表示全量）",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    print("[BOOT] train_raw_cause_bert.py starting...", flush=True)

    device = pick_device(args)
    print(f"[INFO] Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"       VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB", flush=True)

    print("\n[INFO] Loading dataset (processed csv + metadata.json)...", flush=True)
    meta = load_metadata(args.data_dir)

    num_features = int(meta["num_features"])
    num_causes = int(meta.get("num_causes", 0))
    if num_causes <= 1:
        raise ValueError(f"invalid num_causes in metadata: {num_causes}")

    feature_names = meta.get("feature_names", [f"f{i}" for i in range(num_features)])
    numeric_dim = int(meta.get("numeric_dim", num_features))
    categorical_dim = int(meta.get("categorical_dim", 0))
    raw_cat_enc = meta.get("cat_encoders", {})

    cat_encoders: Dict[str, List[str]] = {}
    if isinstance(raw_cat_enc, dict):
        for k, v in raw_cat_enc.items():
            if isinstance(v, list):
                cat_encoders[str(k)] = [str(x) for x in v]

    train_csv = os.path.join(args.data_dir, "train.csv")
    val_csv = os.path.join(args.data_dir, "val.csv")

    print(f"[INFO] Reading train split: {train_csv}", flush=True)
    X_train, y_train = read_processed_csv(train_csv, num_features=num_features)

    print(f"[INFO] Reading val split: {val_csv}", flush=True)
    X_val, y_val = read_processed_csv(val_csv, num_features=num_features)

    if not args.no_normalize:
        X_train = prepare_X_for_bert(X_train, meta, numeric_dim=numeric_dim)
        X_val = prepare_X_for_bert(X_val, meta, numeric_dim=numeric_dim)
        print(
            f"[INFO] z-score on first {numeric_dim} numeric columns only; categorical columns keep raw ids.",
            flush=True,
        )
    else:
        print("[WARN] --no_normalize: BERT sees raw CSV scales; tabular baselines are not comparable.", flush=True)

    if args.max_train_rows and args.max_train_rows > 0:
        n = min(int(args.max_train_rows), len(y_train))
        X_train, y_train = X_train[:n], y_train[:n]
        print(f"       [LIMIT] using first {n} train rows", flush=True)
    if args.max_val_rows and args.max_val_rows > 0:
        n = min(int(args.max_val_rows), len(y_val))
        X_val, y_val = X_val[:n], y_val[:n]
        print(f"       [LIMIT] using first {n} val rows", flush=True)

    print(f"       Train: {len(y_train)} | Val: {len(y_val)}", flush=True)
    print(f"       num_features={num_features} | num_causes={num_causes}", flush=True)
    print(f"       Model={args.model_name}", flush=True)

    cfg = TabularTextConfig(
        feature_names=feature_names,
        numeric_dim=numeric_dim,
        categorical_dim=categorical_dim,
        cat_encoders=cat_encoders,
        max_features_in_text=None,
    )

    train_ds = CauseTabularTextDataset(X_train, y_train, cfg)
    val_ds = CauseTabularTextDataset(X_val, y_val, cfg)

    print("[INFO] Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    print("[INFO] Loading BERT model...", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_causes,
    ).to(device)
    print("[INFO] Model loaded.", flush=True)

    cause_weights = None
    if args.use_class_weight:
        classes = np.unique(y_train)
        w = compute_class_weight("balanced", classes=classes, y=y_train)
        cause_weights = torch.ones(num_causes, dtype=torch.float32)
        for i, c in enumerate(classes):
            cause_weights[int(c)] = float(w[i])
        cause_weights = cause_weights.to(device)
        print(
            "       [INFO] Using balanced class weights for cause:",
            cause_weights.detach().cpu().numpy().tolist(),
            flush=True,
        )

    criterion = torch.nn.CrossEntropyLoss(weight=cause_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    collator = Collator(tokenizer, max_length=args.max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    num_training_steps = max(1, int(args.epochs) * len(train_loader))
    warmup_steps = max(1, int(num_training_steps * float(args.warmup_ratio)))
    lr_scheduler = get_linear_schedule_with_warmup(
        opt, num_warmup_steps=warmup_steps, num_training_steps=num_training_steps
    )
    print(
        f"[INFO] LR schedule: linear warmup+decay | total_optimizer_steps≈{num_training_steps} | warmup_steps={warmup_steps}",
        flush=True,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    print(
        f"\n[INFO] Start training cause-only (BERT) "
        f"(epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, monitor={args.monitor}, max_length={args.max_length})",
        flush=True,
    )
    print("=" * 110, flush=True)

    best = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model=model,
            loader=train_loader,
            opt=opt,
            device=device,
            criterion=criterion,
            amp=args.amp,
            scaler=scaler,
            scheduler=lr_scheduler,
        )

        metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            num_causes=num_causes,
            export_cm=args.export_cm,
        )

        monitor_val = float(metrics[args.monitor])

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss={loss:.4f} | "
            f"Acc={metrics['acc']:.4f} | "
            f"Precision={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1_w={metrics['f1']:.4f} | "
            f"F1_macro={metrics['f1_macro']:.4f} | "
            f"LR={opt.param_groups[0]['lr']:.6g}",
            flush=True,
        )

        if args.export_cm and "confusion_matrix" in metrics:
            print("Confusion matrix (rows=true, cols=pred):", flush=True)
            print(metrics["confusion_matrix"], flush=True)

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
                    "task": "cause",
                    "num_labels": num_causes,
                },
                args.save,
            )
            print(f"  [SAVED] Best cause(BERT) model -> {args.save} (best {args.monitor}={best:.4f})", flush=True)
        else:
            epochs_no_improve += 1

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"[EARLY STOP] No {args.monitor} improvement for {epochs_no_improve} epochs "
                f"(best={best:.4f} at epoch {best_epoch}).",
                flush=True,
            )
            break

    print("=" * 110, flush=True)
    print(
        f"[DONE] Cause(BERT) training finished. Best checkpoint: {args.save} "
        f"(best {args.monitor}={best:.4f} at epoch {best_epoch})",
        flush=True,
    )

    _eval_test_if_available(
        args=args,
        device=device,
        model=model,
        meta=meta,
        numeric_dim=numeric_dim,
        num_features=num_features,
        num_labels=num_causes,
        cfg=cfg,
        collator=collator,
        DatasetCls=CauseTabularTextDataset,
        label_name="cause",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        print("[FATAL] Exception occurred:", flush=True)
        traceback.print_exc()
        raise
