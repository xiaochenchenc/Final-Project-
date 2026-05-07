# train_bert_ablation.py
# BERT/DistilBERT 表格文本分类 — 消融版（标准模块可开关），支持 cause / severity
# 依赖 train_cause_bert 中的 Dataset / metrics / 加权 Trainer 等逻辑，避免重复实现。

import os
import sys
import json
import argparse
import random

import numpy as np
import torch
from typing import Any, Dict, Optional

from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_cause_bert import (  # noqa: E402
    set_seed,
    load_metadata,
    load_split_csv,
    TabTextDataset,
    make_compute_metrics,
    MetricsConfig,
    WeightedTrainer,
    build_cause_class_weights,
)
from train_severity_bert import build_severity_class_weights  # noqa: E402

from src.model_bert_ablation import BertForSequenceClassificationAblation, BertAblationConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="BERT ablation: tabular-as-text classification (cause or severity)")
    ap.add_argument("--task", type=str, required=True, choices=["cause", "severity"])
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
    ap.add_argument("--out_dir", type=str, default="checkpoints_bert_ablation")
    ap.add_argument(
        "--no_task_subdir",
        action="store_true",
        help="不把输出写到 out_dir/cause 或 out_dir/severity 子目录（批量消融时为每个实验单独传 out_dir）",
    )

    ap.add_argument(
        "--bert_no_encoder",
        action="store_true",
        help="消融：不使用 Transformer 编码器堆叠，仅用 embedding + 池化 + 分类头",
    )
    ap.add_argument(
        "--bert_pooling",
        type=str,
        default="mean",
        choices=["mean", "cls"],
        help="消融：池化方式（cls=首 token；mean=mask 加权平均）",
    )
    ap.add_argument(
        "--bert_classifier",
        type=str,
        default="mlp",
        choices=["linear", "mlp"],
        help="消融：分类头 linear 或 2-layer MLP",
    )

    ap.add_argument(
        "--no_class_weight",
        action="store_true",
        help="不使用 balanced 类别权重（cause/severity 均适用）",
    )
    ap.add_argument(
        "--monitor",
        type=str,
        default="f1_macro",
        choices=["f1_macro", "f1_weighted", "acc"],
        help="早停与 best checkpoint 指标",
    )

    args = ap.parse_args()
    set_seed(args.seed)

    metadata = load_metadata(args.data_dir)
    label_col = "cause_id" if args.task == "cause" else "severity_id"

    if args.task == "cause":
        num_labels = int(metadata.get("num_causes", 0))
        if num_labels <= 1:
            raise ValueError(f"invalid num_causes: {num_labels}")
    else:
        num_labels = int(metadata.get("num_severity", 0))
        if num_labels <= 1:
            num_labels = 3

    bert_cfg = BertAblationConfig(
        use_encoder=not args.bert_no_encoder,
        pooling=args.bert_pooling,
        classifier=args.bert_classifier,
        dropout=0.1,
    )

    print(f"[INFO] task={args.task} num_labels={num_labels} data_dir={args.data_dir}")
    print(f"[INFO] BertAblationConfig={bert_cfg.to_dict()} | class_weight={not args.no_class_weight} | monitor={args.monitor}")

    df_train = load_split_csv(args.data_dir, "train")
    df_val = load_split_csv(args.data_dir, "val")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = TabTextDataset(
        df_train, label_col=label_col, tokenizer=tokenizer, metadata=metadata, max_length=args.max_length
    )
    val_ds = TabTextDataset(df_val, label_col=label_col, tokenizer=tokenizer, metadata=metadata, max_length=args.max_length)

    model = BertForSequenceClassificationAblation(args.model_name, num_labels=num_labels, cfg=bert_cfg)

    class_weights: Optional[torch.Tensor] = None
    if not args.no_class_weight:
        if args.task == "cause":
            class_weights = build_cause_class_weights(df_train, num_labels)
        else:
            class_weights = build_severity_class_weights(df_train, num_labels)
        print("[INFO] CE class weights (balanced):", class_weights.detach().cpu().numpy().tolist())

    out_dir = args.out_dir
    if not args.no_task_subdir:
        if args.task == "cause":
            out_dir = os.path.join(args.out_dir, "cause")
        else:
            out_dir = os.path.join(args.out_dir, "severity")

    training_args = TrainingArguments(
        output_dir=out_dir,
        overwrite_output_dir=True,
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

    topk = [3, 5] if args.task == "cause" else [2, 3]
    compute_metrics = make_compute_metrics(MetricsConfig(num_labels=num_labels, topk=topk))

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

    def _jsonable(v: Any):
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, torch.Tensor):
            return float(v.detach().cpu().item()) if v.numel() == 1 else v.detach().cpu().tolist()
        return v

    metrics_serial: Dict[str, Any] = {k: _jsonable(v) for k, v in metrics.items()}
    metrics_path = os.path.join(out_dir, "ablation_val_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "final_eval": metrics_serial,
                "best_metric": _jsonable(trainer.state.best_metric)
                if trainer.state.best_metric is not None
                else None,
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "metric_for_best_model": args.monitor,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[SAVED] val metrics -> {metrics_path}")

    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

    cfg_path = os.path.join(out_dir, "bert_ablation_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": args.task,
                "model_name": args.model_name,
                "num_labels": num_labels,
                "bert_ablation": bert_cfg.to_dict(),
                "no_class_weight": bool(args.no_class_weight),
                "monitor": args.monitor,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[SAVED] best model -> {out_dir}")
    print(f"[SAVED] ablation config -> {cfg_path}")


if __name__ == "__main__":
    main()
