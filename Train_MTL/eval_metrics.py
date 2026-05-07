# eval_metrics.py
# 在指定 split 上打印 Accuracy / Precision / Recall / F1（weighted + macro）
# 支持：tabular Transformer 的 .pt 权重；BERT/DistilBERT 的 HF 目录或消融训练目录。

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate import evaluate_model, load_model  # noqa: E402
from src.dataset_raw import AccidentRawDataset  # noqa: E402
from train_cause_bert import TabTextDataset, load_metadata, load_split_csv  # noqa: E402


def _print_block(title: str, acc: float, pw: float, rw: float, f1w: float, pm: float, rm: float, f1m: float):
    print(f"\n{title}")
    print(f"  Accuracy:           {acc:.4f}")
    print(f"  Precision (weighted): {pw:.4f}   (macro): {pm:.4f}")
    print(f"  Recall (weighted):    {rw:.4f}   (macro): {rm:.4f}")
    print(f"  F1 (weighted):        {f1w:.4f}   (macro): {f1m:.4f}")


def _metrics_from_lists(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return acc, pw, rw, f1w, pm, rm, f1m


def run_raw(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    meta_path = args.metadata or os.path.join(args.data_dir, "metadata.json")
    print(f"[INFO] device={device} | mode=raw | task={args.task} | split={args.split}")
    print(f"[INFO] checkpoint={args.checkpoint}")
    print(f"[INFO] metadata={meta_path} | data_dir={args.data_dir}")

    model, meta, ck = load_model(args.checkpoint, meta_path, device=str(device), task=args.task)
    ds = AccidentRawDataset(args.split, processed_dir=args.data_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    results = evaluate_model(model, loader, device, meta, task=args.task)

    print("\n" + "=" * 72)
    print(f"Raw Transformer / MTL 权重 — {args.split} 集")
    print("=" * 72)
    if args.task in ("cause", "both"):
        c = results["cause"]
        _print_block(
            "【Cause】",
            c["accuracy"],
            c["precision"],
            c["recall"],
            c["f1"],
            c["precision_macro"],
            c["recall_macro"],
            c["f1_macro"],
        )
    if args.task in ("severity", "both"):
        s = results["severity"]
        _print_block(
            "【Severity】",
            s["accuracy"],
            s["precision"],
            s["recall"],
            s["f1"],
            s["precision_macro"],
            s["recall_macro"],
            s["f1_macro"],
        )


def _load_bert_like_model(ckpt_dir: str, device: torch.device):
    """标准 HF 序列分类 或 train_bert_ablation 保存的自定义头。"""
    abl_path = os.path.join(ckpt_dir, "bert_ablation_config.json")
    if os.path.isfile(abl_path):
        from src.model_bert_ablation import BertAblationConfig, BertForSequenceClassificationAblation

        with open(abl_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        model_name = blob.get("model_name", "distilbert-base-uncased")
        num_labels = int(blob.get("num_labels", 2))
        cfg = BertAblationConfig.from_dict(blob.get("bert_ablation") or {})
        model = BertForSequenceClassificationAblation(model_name, num_labels=num_labels, cfg=cfg)
        bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
        if not os.path.isfile(bin_path):
            raise FileNotFoundError(f"缺少 {bin_path}（消融目录需含 pytorch_model.bin）")
        state = torch.load(bin_path, map_location="cpu")
        if isinstance(state, dict) and any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        return model.to(device), model_name

    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    mn = getattr(model.config, "name_or_path", None) or ckpt_dir
    return model, str(mn)


@torch.no_grad()
def run_bert(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[INFO] device={device} | mode=bert | task={args.task} | split={args.split}")
    print(f"[INFO] checkpoint_dir={args.checkpoint_dir} | data_dir={args.data_dir}")

    metadata = load_metadata(args.data_dir)
    df = load_split_csv(args.data_dir, args.split)
    label_col = "cause_id" if args.task == "cause" else "severity_id"

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, use_fast=True)
    model, _mn = _load_bert_like_model(args.checkpoint_dir, device)
    model.eval()

    eval_ds = TabTextDataset(
        df,
        label_col=label_col,
        tokenizer=tokenizer,
        metadata=metadata,
        max_length=args.max_length,
    )
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)
    loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    y_true, y_pred = [], []
    for batch in tqdm(loader, desc="bert predict", leave=False):
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        pred = logits.argmax(dim=-1).detach().cpu().tolist()
        y_pred.extend(pred)
        y_true.extend(labels.numpy().tolist())

    acc, pw, rw, f1w, pm, rm, f1m = _metrics_from_lists(y_true, y_pred)
    print("\n" + "=" * 72)
    print(f"BERT / DistilBERT — {args.task} — {args.split} 集 (n={len(y_true)})")
    print("=" * 72)
    _print_block("【单任务】", acc, pw, rw, f1w, pm, rm, f1m)


def main():
    ap = argparse.ArgumentParser(description="打印 Acc / P / R / F1（weighted + macro）")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_raw = sub.add_parser("raw", help="tabular Transformer / 单任务或 MTL 的 .pt")
    p_raw.add_argument("--checkpoint", type=str, required=True)
    p_raw.add_argument("--data_dir", type=str, default="Data/processed_group5")
    p_raw.add_argument("--metadata", type=str, default=None, help="默认使用 {data_dir}/metadata.json")
    p_raw.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p_raw.add_argument("--task", type=str, default="both", choices=["cause", "severity", "both"])
    p_raw.add_argument("--batch_size", type=int, default=64)
    p_raw.add_argument("--device", type=str, default=None)
    p_raw.set_defaults(func=run_raw)

    p_bert = sub.add_parser("bert", help="HF checkpoint 目录 或 train_bert_ablation 输出目录")
    p_bert.add_argument("--checkpoint_dir", type=str, required=True)
    p_bert.add_argument("--data_dir", type=str, default="Data/processed_group5")
    p_bert.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p_bert.add_argument("--task", type=str, required=True, choices=["cause", "severity"])
    p_bert.add_argument("--batch_size", type=int, default=32)
    p_bert.add_argument("--max_length", type=int, default=256)
    p_bert.add_argument("--device", type=str, default=None)
    p_bert.set_defaults(func=run_bert)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
