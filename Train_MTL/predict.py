# predict.py
# 使用训练好的模型进行预测

import torch
import json
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.raw_mtl_factory import build_accident_raw_mtl
from src.dataset_raw import AccidentRawDataset


def load_model(checkpoint_path, metadata_path, device="cuda"):
    """加载训练好的模型"""
    with open(metadata_path, encoding="utf-8") as f:
        meta = json.load(f)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model, _ = build_accident_raw_mtl(meta, checkpoint)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    
    return model, meta, checkpoint


def predict_single(model, features, meta, device="cuda"):
    """预测单条样本"""
    # 归一化特征
    mean = np.array(meta["mean"], dtype=np.float32)
    std = np.array(meta["std"], dtype=np.float32)
    features_norm = (features - mean) / std
    
    # 转换为 tensor
    x = torch.tensor(features_norm, dtype=torch.float32).unsqueeze(0).to(device)
    
    # 预测
    with torch.no_grad():
        cause_logits, severity_logits = model(x)
        cause_probs = torch.softmax(cause_logits, dim=1)[0]
        severity_probs = torch.softmax(severity_logits, dim=1)[0]
        
        cause_pred = cause_logits.argmax(1).item()
        severity_pred = severity_logits.argmax(1).item()
        
        # 获取 top-3 致因预测
        top3_cause = torch.topk(cause_probs, k=min(3, len(cause_probs)))
    
    return {
        "cause_pred": cause_pred,
        "cause_prob": cause_probs[cause_pred].item(),
        "top3_cause": [
            {"id": int(top3_cause.indices[i]), "prob": float(top3_cause.values[i])}
            for i in range(len(top3_cause.indices))
        ],
        "severity_pred": severity_pred,
        "severity_label": ["低", "中", "高"][severity_pred],
        "severity_prob": severity_probs[severity_pred].item(),
        "severity_probs": {
            "低": float(severity_probs[0]),
            "中": float(severity_probs[1]),
            "高": float(severity_probs[2]),
        }
    }


def predict_batch(model, dataset, device="cuda", top_k=5):
    """批量预测"""
    from torch.utils.data import DataLoader
    
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    all_cause_preds = []
    all_severity_preds = []
    all_cause_probs = []
    all_severity_probs = []
    
    model.eval()
    with torch.no_grad():
        for x, y_cause, y_severity in loader:
            x = x.to(device)
            cause_logits, severity_logits = model(x)
            
            all_cause_preds.extend(cause_logits.argmax(1).cpu().tolist())
            all_severity_preds.extend(severity_logits.argmax(1).cpu().tolist())
            all_cause_probs.extend(torch.softmax(cause_logits, dim=1).cpu().tolist())
            all_severity_probs.extend(torch.softmax(severity_logits, dim=1).cpu().tolist())
    
    return {
        "cause_preds": all_cause_preds,
        "severity_preds": all_severity_preds,
        "cause_probs": all_cause_probs,
        "severity_probs": all_severity_probs,
    }


def main():
    parser = argparse.ArgumentParser(description="使用训练好的模型进行预测")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/raw_mtl.pt", help="模型权重路径")
    parser.add_argument("--metadata", type=str, default="Data/processed/metadata.json", help="元数据路径")
    parser.add_argument("--data", type=str, default="test", choices=["train", "val", "test"], help="预测哪个数据集")
    parser.add_argument("--data_dir", type=str, default="Data/processed", help="数据目录")
    parser.add_argument("--device", type=str, default=None, help="设备: cuda 或 cpu")
    parser.add_argument("--output", type=str, default=None, help="输出文件路径（可选）")
    args = parser.parse_args()
    
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[INFO] 使用设备: {device}")
    
    # 加载模型
    print("[INFO] 加载模型...")
    model, meta, checkpoint = load_model(args.checkpoint, args.metadata, device)
    print(f"[INFO] 模型加载完成（训练轮数: {checkpoint['epoch']}）")
    print(f"[INFO] 验证集性能: 致因Acc={checkpoint['metrics']['acc_cause']:.4f}, 严重度Acc={checkpoint['metrics']['acc_severity']:.4f}")
    
    # 加载数据集
    print(f"[INFO] 加载 {args.data} 数据集...")
    dataset = AccidentRawDataset(args.data, args.data_dir)
    print(f"[INFO] 数据集大小: {len(dataset)}")
    
    # 批量预测
    print("[INFO] 开始预测...")
    results = predict_batch(model, dataset, device)
    
    # 统计结果
    print("\n" + "=" * 60)
    print("预测结果统计:")
    print("=" * 60)
    
    # 严重度分布
    severity_counts = {}
    for pred in results["severity_preds"]:
        label = ["低", "中", "高"][pred]
        severity_counts[label] = severity_counts.get(label, 0) + 1
    
    print("\n严重度预测分布:")
    for label, count in sorted(severity_counts.items()):
        pct = count / len(results["severity_preds"]) * 100
        print(f"  {label}: {count} ({pct:.2f}%)")
    
    # Top-5 致因预测
    cause_counts = {}
    for pred in results["cause_preds"]:
        cause_counts[pred] = cause_counts.get(pred, 0) + 1
    
    top5_causes = sorted(cause_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\nTop-5 事故致因预测:")
    for cause_id, count in top5_causes:
        pct = count / len(results["cause_preds"]) * 100
        print(f"  致因ID {cause_id}: {count} ({pct:.2f}%)")
    
    # 保存结果（如果指定输出文件）
    if args.output:
        output_data = {
            "cause_preds": results["cause_preds"],
            "severity_preds": results["severity_preds"],
            "cause_probs": results["cause_probs"],
            "severity_probs": results["severity_probs"],
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] 结果已保存到: {args.output}")
    
    print("\n[DONE] 预测完成！")


if __name__ == "__main__":
    main()
