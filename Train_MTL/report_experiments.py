# report_experiments.py
# 一键：在 val/test 上复现指标、导出 CSV/JSON、混淆矩阵 PNG、消融柱状图（需与训练时同一 data_dir）。

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate import evaluate_model, load_model  # noqa: E402
from src.dataset_raw import AccidentRawDataset  # noqa: E402


def _plot_cm(y_true: List[int], y_pred: List[int], labels: List[str], title: str, out_path: str):
    lab_idx = list(range(len(labels)))
    cm = confusion_matrix(y_true, y_pred, labels=lab_idx)
    n = len(labels)
    side = max(4.2, 0.38 * n)
    # 略增高，给标题与底部旋转标签留边距，避免 tight_layout 裁切
    fig_h = side + 1.35
    fig, ax = plt.subplots(figsize=(side + 0.5, fig_h))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Pred")
    ax.set_ylabel("True")
    # 标题仅用于区分实验名（如 raw_cause），指标见 CSV/终端输出
    ax.set_title(
        "\n".join(textwrap.wrap(str(title), width=48)) if len(str(title)) > 40 else str(title),
        fontsize=12,
        pad=14,
        loc="center",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.82, bottom=0.18)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def _eval_one(
    name: str,
    ckpt_path: str,
    task: str,
    data_dir: str,
    split: str,
    meta_path: str,
    device: torch.device,
    batch_size: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        model, meta, _ = load_model(ckpt_path, meta_path, str(device), task=task)
    except Exception as e:
        return None, f"{name}: load failed -> {e}"
    ds = AccidentRawDataset(split, processed_dir=data_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    res = evaluate_model(model, loader, device, meta, task=task)
    if task == "cause":
        block = res["cause"]
    else:
        block = res["severity"]
    metrics = {
        "name": name,
        "checkpoint": ckpt_path,
        "task": task,
        "split": split,
        "data_dir": data_dir,
        "n_samples": len(ds),
        "accuracy": float(block["accuracy"]),
        "precision_w": float(block["precision"]),
        "recall_w": float(block["recall"]),
        "f1_w": float(block["f1"]),
        "precision_macro": float(block["precision_macro"]),
        "recall_macro": float(block["recall_macro"]),
        "f1_macro": float(block["f1_macro"]),
    }
    y_true = block["true"]
    y_pred = block["predictions"]
    num = int(meta["num_causes" if task == "cause" else "num_severity"])
    if task == "severity":
        plot_labels = meta.get("severity_labels", ["low", "mid", "high"])
        if not isinstance(plot_labels, list) or len(plot_labels) != num:
            plot_labels = [str(i) for i in range(num)]
    else:
        plot_labels = [str(i) for i in range(num)]
    return {"metrics": metrics, "y_true": y_true, "y_pred": y_pred, "plot_labels": plot_labels}, None


def _plot_ablation_bars(csv_path: str, out_dir: str):
    if not os.path.isfile(csv_path):
        return
    df = pd.read_csv(csv_path)
    raw = df[df["group"].astype(str).str.startswith("raw_")].copy()
    if raw.empty:
        return
    raw = raw.sort_values("exp")
    fig_w = max(9.0, 0.5 * len(raw))
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))
    x = np.arange(len(raw))
    w = 0.35
    acc = pd.to_numeric(raw["acc"], errors="coerce").fillna(0).values
    f1 = pd.to_numeric(raw["f1"], errors="coerce").fillna(0).values
    ax.bar(x - w / 2, acc, width=w, label="Acc")
    ax.bar(x + w / 2, f1, width=w, label="F1 (weighted)")
    ax.set_xticks(x)
    ax.set_xticklabels(raw["exp"].tolist(), rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Raw Transformer ablation (summary CSV)", fontsize=12, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.28)
    p = os.path.join(out_dir, "ablation_raw_acc_f1.png")
    fig.savefig(p, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    print(f"[SAVED] {p}")


def _collect_bert_json_metrics(base_dir: str, out_dir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    pattern = os.path.join(base_dir, "**", "ablation_val_metrics.json")
    for jpath in glob.glob(pattern, recursive=True):
        try:
            with open(jpath, "r", encoding="utf-8") as f:
                blob = json.load(f)
        except Exception:
            continue
        fe = blob.get("final_eval") or {}
        rows.append(
            {
                "dir": os.path.dirname(jpath),
                "eval_acc": fe.get("eval_acc"),
                "eval_f1_macro": fe.get("eval_f1_macro"),
                "eval_f1_weighted": fe.get("eval_f1_weighted"),
                "best_metric": blob.get("best_metric"),
            }
        )
    if rows:
        df = pd.DataFrame(rows)
        csv_out = os.path.join(out_dir, "bert_ablation_val_metrics.csv")
        df.to_csv(csv_out, index=False)
        print(f"[SAVED] {csv_out}")
        df["exp"] = df["dir"].apply(lambda p: os.path.basename(os.path.normpath(p)))
        df = df.sort_values("exp")
        fig_w = max(9.0, 0.52 * len(df))
        fig, ax = plt.subplots(figsize=(fig_w, 5.2))
        x = np.arange(len(df))
        w = 0.35
        ax.bar(x - w / 2, pd.to_numeric(df["eval_acc"], errors="coerce").fillna(0), width=w, label="eval_acc")
        ax.bar(x + w / 2, pd.to_numeric(df["eval_f1_macro"], errors="coerce").fillna(0), width=w, label="eval_f1_macro")
        ax.set_xticks(x)
        ax.set_xticklabels(df["exp"].tolist(), rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        fig.suptitle("BERT ablation (ablation_val_metrics.json)", fontsize=12, y=0.98)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.30)
        bp = os.path.join(out_dir, "bert_ablation_eval_bars.png")
        fig.savefig(bp, dpi=160, bbox_inches="tight", pad_inches=0.35)
        plt.close(fig)
        print(f"[SAVED] {bp}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="验证 checkpoint + 混淆矩阵 + 消融图")
    ap.add_argument("--data_dir", type=str, default="Data/processed_ablation_small", help="须与训练该权重时一致")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--out_dir", type=str, default="results/experiment_report")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument(
        "--summary_csv",
        type=str,
        default="results/ablation_quick/ablation_summary_quick.csv",
        help="若存在则画 raw 消融柱状图",
    )
    ap.add_argument(
        "--bert_metrics_glob",
        type=str,
        default="checkpoints_bert_ablation_quick",
        help="递归收集该目录下 ablation_val_metrics.json",
    )
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    meta_path = os.path.join(args.data_dir, "metadata.json")
    os.makedirs(args.out_dir, exist_ok=True)

    jobs: List[Tuple[str, str, str]] = []
    root = os.path.dirname(os.path.abspath(__file__))
    for p in [
        os.path.join(root, "checkpoints", "raw_cause.pt"),
        os.path.join(root, "checkpoints", "raw_severity.pt"),
    ]:
        if os.path.isfile(p):
            task = "cause" if "cause" in os.path.basename(p) else "severity"
            jobs.append((os.path.splitext(os.path.basename(p))[0], p, task))
    aq = os.path.join(root, "checkpoints", "ablation_quick")
    if os.path.isdir(aq):
        for p in sorted(glob.glob(os.path.join(aq, "raw_*.pt"))):
            name = os.path.splitext(os.path.basename(p))[0]
            task = "cause" if "cause" in name else "severity"
            jobs.append((name, p, task))

    rows: List[Dict[str, Any]] = []
    print(f"[INFO] device={device} | data_dir={args.data_dir} | split={args.split} | jobs={len(jobs)}", flush=True)

    for name, path, task in jobs:
        out, err = _eval_one(name, path, task, args.data_dir, args.split, meta_path, device, args.batch_size)
        if err:
            print("[WARN]", err, flush=True)
            continue
        metrics = out["metrics"]
        y_true = out["y_true"]
        y_pred = out["y_pred"]
        plot_labels = out["plot_labels"]
        rows.append(metrics)
        cm_path = os.path.join(args.out_dir, f"cm_{name}_{args.split}.png")
        _plot_cm(y_true, y_pred, plot_labels, name, cm_path)
        print(f"[OK] {name} | acc={metrics['accuracy']:.4f} f1_w={metrics['f1_w']:.4f} f1_macro={metrics['f1_macro']:.4f} -> {cm_path}")

    if rows:
        dfm = pd.DataFrame(rows)
        csv_path = os.path.join(args.out_dir, f"verify_metrics_{args.split}.csv")
        dfm.to_csv(csv_path, index=False, encoding="utf-8-sig")
        js_path = os.path.join(args.out_dir, f"verify_metrics_{args.split}.json")
        dfm.to_json(js_path, orient="records", force_ascii=False, indent=2)
        print(f"[SAVED] {csv_path}")
        print(f"[SAVED] {js_path}")

    summ = os.path.join(root, args.summary_csv) if not os.path.isabs(args.summary_csv) else args.summary_csv
    _plot_ablation_bars(summ, args.out_dir)

    bert_base = os.path.join(root, args.bert_metrics_glob) if not os.path.isabs(args.bert_metrics_glob) else args.bert_metrics_glob
    _collect_bert_json_metrics(bert_base, args.out_dir)

    print("\n[DONE] 输出目录:", os.path.abspath(args.out_dir))
    print("打开 PNG：混淆矩阵、ablation_raw_acc_f1.png（若 CSV 存在）")


if __name__ == "__main__":
    main()
