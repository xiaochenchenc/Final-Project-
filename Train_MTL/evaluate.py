# evaluate.py
# 在测试集上评估模型性能

import torch
import json
import sys
import os
import argparse
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_raw_mtl import AccidentRawMTL
from src.dataset_raw import AccidentRawDataset
from torch.utils.data import DataLoader


def load_model(checkpoint_path, metadata_path, device="cuda", task="both"):
    """加载训练好的模型。

    task 可为 "cause"、"severity" 或 "both"，用以创建对应的单任务/多任务模型。
    """
    # load checkpoint first to detect trained num_causes (to avoid shape mismatch)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # load metadata
    with open(metadata_path, encoding="utf-8") as f:
        meta = json.load(f)

    num_causes = meta.get("num_causes")
    # infer num_causes from checkpoint if possible
    try:
        state = checkpoint.get("model", checkpoint)
        if isinstance(state, dict) and "head_cause.3.weight" in state:
            ck_num_causes = state["head_cause.3.weight"].shape[0]
            if ck_num_causes != num_causes:
                print(f"[WARN] metadata num_causes={num_causes} differs from checkpoint head size={ck_num_causes}. Using checkpoint value.")
                num_causes = int(ck_num_causes)
    except Exception:
        pass

    extra = checkpoint.get("extra") or {}
    emb_dim = int(extra.get("emb_dim", 128))
    n_heads = int(extra.get("n_heads", 4))
    n_layers = int(extra.get("n_layers", 2))

    # select model type based on task
    if task == "cause":
        model_type = extra.get("model_type", "CauseModel")
        if model_type == "CauseModelAblation":
            from src.model_single_ablation import CauseModelAblation, SingleTaskAblationConfig

            cfg = SingleTaskAblationConfig.from_dict(extra.get("ablation") or {})
            model = CauseModelAblation(
                num_features=meta["num_features"],
                emb_dim=emb_dim,
                n_heads=n_heads,
                num_causes=num_causes,
                cfg=cfg,
            )
        else:
            from src.model_single import CauseModel

            model = CauseModel(
                num_features=meta["num_features"],
                emb_dim=emb_dim,
                n_heads=n_heads,
                n_layers=n_layers,
                num_causes=num_causes,
            )
    elif task == "severity":
        model_type = extra.get("model_type", "SeverityModel")
        if model_type == "SeverityModelAblation":
            from src.model_single_ablation import SeverityModelAblation, SingleTaskAblationConfig

            cfg = SingleTaskAblationConfig.from_dict(extra.get("ablation") or {})
            model = SeverityModelAblation(
                num_features=meta["num_features"],
                emb_dim=emb_dim,
                n_heads=n_heads,
                num_severity=meta["num_severity"],
                cfg=cfg,
            )
        else:
            from src.model_single import SeverityModel

            model = SeverityModel(
                num_features=meta["num_features"],
                emb_dim=emb_dim,
                n_heads=n_heads,
                n_layers=n_layers,
                num_severity=meta["num_severity"],
            )
    else:
        from src.raw_mtl_factory import build_accident_raw_mtl

        model, num_causes = build_accident_raw_mtl(meta, checkpoint, num_causes=num_causes)

    state = checkpoint.get("model", checkpoint)

    # adapt weights when loading a multi-task checkpoint into a single-task model
    if task == "cause":
        # if checkpoint is MTL it will have head_cause and head_severity
        if isinstance(state, dict) and any(k.startswith("head_cause") for k in state):
            adapted = {}
            for k, v in state.items():
                if k.startswith("head_cause"):
                    # rename head_cause -> head
                    newk = "head" + k[len("head_cause"):]
                    adapted[newk] = v
                elif k.startswith("head_severity"):
                    # drop severity weights
                    continue
                else:
                    adapted[k] = v
            state = adapted
    elif task == "severity":
        if isinstance(state, dict) and any(k.startswith("head_severity") for k in state):
            adapted = {}
            for k, v in state.items():
                if k.startswith("head_severity"):
                    newk = "head" + k[len("head_severity"):]
                    adapted[newk] = v
                elif k.startswith("head_cause"):
                    continue
                else:
                    adapted[k] = v
            state = adapted

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, meta, checkpoint


def evaluate_model(model, loader, device, meta, task="both"):
    """评估模型。

    根据 task 参数决定计算哪些指标。
    """
    cause_preds, cause_true = [], []
    severity_preds, severity_true = [], []
    
    model.eval()
    with torch.no_grad():
        for x, y_cause, y_severity in loader:
            x = x.to(device)
            if task == "cause":
                cause_logits = model(x)
                cause_preds.extend(cause_logits.argmax(1).cpu().tolist())
                cause_true.extend(y_cause.cpu().tolist())
            elif task == "severity":
                sev_logits = model(x)
                severity_preds.extend(sev_logits.argmax(1).cpu().tolist())
                severity_true.extend(y_severity.cpu().tolist())
            else:
                cause_logits, severity_logits = model(x)
                cause_preds.extend(cause_logits.argmax(1).cpu().tolist())
                cause_true.extend(y_cause.cpu().tolist())
                severity_preds.extend(severity_logits.argmax(1).cpu().tolist())
                severity_true.extend(y_severity.cpu().tolist())
    
    out = {}
    if task in ("cause", "both"):
        acc_cause = accuracy_score(cause_true, cause_preds)
        p_c, r_c, f1_c, _ = precision_recall_fscore_support(
            cause_true, cause_preds, average="weighted", zero_division=0
        )
        p_cm, r_cm, f1_cm, _ = precision_recall_fscore_support(
            cause_true, cause_preds, average="macro", zero_division=0
        )
        out["cause"] = {
            "accuracy": acc_cause,
            "precision": p_c,
            "recall": r_c,
            "f1": f1_c,
            "precision_macro": p_cm,
            "recall_macro": r_cm,
            "f1_macro": f1_cm,
            "predictions": cause_preds,
            "true": cause_true,
        }
    if task in ("severity", "both"):
        acc_severity = accuracy_score(severity_true, severity_preds)
        p_s, r_s, f1_s, _ = precision_recall_fscore_support(
            severity_true, severity_preds, average="weighted", zero_division=0
        )
        p_sm, r_sm, f1_sm, _ = precision_recall_fscore_support(
            severity_true, severity_preds, average="macro", zero_division=0
        )
        out["severity"] = {
            "accuracy": acc_severity,
            "precision": p_s,
            "recall": r_s,
            "f1": f1_s,
            "precision_macro": p_sm,
            "recall_macro": r_sm,
            "f1_macro": f1_sm,
            "predictions": severity_preds,
            "true": severity_true,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="评估模型在测试集上的性能")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/raw_mtl.pt", help="模型权重路径")
    parser.add_argument("--metadata", type=str, default="Data/processed/metadata.json", help="元数据路径")
    parser.add_argument("--data", type=str, default="test", choices=["train", "val", "test"], help="评估哪个数据集")
    parser.add_argument("--data_dir", type=str, default="Data/processed", help="数据目录")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--device", type=str, default=None, help="设备: cuda 或 cpu")
    parser.add_argument("--task", type=str, default="both", choices=["cause","severity","both"], help="只计算哪一个任务的指标")
    args = parser.parse_args()
    
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[INFO] 使用设备: {device}")
    
    # 加载模型
    print("[INFO] 加载模型...")
    model, meta, checkpoint = load_model(args.checkpoint, args.metadata, device, task=args.task)
    print(f"[INFO] 模型加载完成（训练轮数: {checkpoint['epoch']}）")
    
    # 加载数据集
    print(f"[INFO] 加载 {args.data} 数据集...")
    dataset = AccidentRawDataset(args.data, args.data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    print(f"[INFO] 数据集大小: {len(dataset)}")
    
    # 评估
    print("[INFO] 开始评估...")
    results = evaluate_model(model, loader, device, meta, task=args.task)
    
    # 打印结果
    print("\n" + "=" * 70)
    print(f"模型在 {args.data} 集上的性能评估")
    print("=" * 70)
    
    if args.task in ("cause","both"):
        print("\n【事故致因分类】")
        print(f"  准确率 (Accuracy): {results['cause']['accuracy']:.4f}")
        print(f"  精确率 (weighted): {results['cause']['precision']:.4f}  |  macro: {results['cause']['precision_macro']:.4f}")
        print(f"  召回率 (weighted): {results['cause']['recall']:.4f}  |  macro: {results['cause']['recall_macro']:.4f}")
        print(f"  F1 (weighted): {results['cause']['f1']:.4f}  |  macro: {results['cause']['f1_macro']:.4f}")
        if args.task == "cause":
            print("(忽略严重度任务，因为指定只评估cause)")
    if args.task in ("severity","both"):
        print("\n【事故严重度预测】")
        print(f"  准确率 (Accuracy): {results['severity']['accuracy']:.4f}")
        print(f"  精确率 (weighted): {results['severity']['precision']:.4f}  |  macro: {results['severity']['precision_macro']:.4f}")
        print(f"  召回率 (weighted): {results['severity']['recall']:.4f}  |  macro: {results['severity']['recall_macro']:.4f}")
        print(f"  F1 (weighted): {results['severity']['f1']:.4f}  |  macro: {results['severity']['f1_macro']:.4f}")
        if args.task == "severity":
            print("(忽略致因任务，因为指定只评估severity)")
    
    # 严重度混淆矩阵（仅当 severity 结果可用时）
    if 'severity' in results:
        print("\n【严重度预测混淆矩阵】")
        cm = confusion_matrix(results['severity']['true'], results['severity']['predictions'])
        labels = meta.get('severity_labels', ['低', '中', '高'])
        print("      低  中  高")
        for i, label in enumerate(labels):
            print(f"{label}  {cm[i][0]:4d} {cm[i][1]:4d} {cm[i][2]:4d}")
    else:
        print("\n【严重度预测混淆矩阵】跳过（未评估 severity 任务）")
    
    print("\n[DONE] 评估完成！")


if __name__ == "__main__":
    main()
