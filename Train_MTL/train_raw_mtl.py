# # train_raw_mtl.py
# # 从 Data/data_raw.csv 出发：先跑 Data_Process/prepare_data_raw.py 生成 Data/processed，
# # 再运行本脚本训练 Transformer 多任务（事故致因 + 严重度）

# import os
# import sys
# import argparse
# import torch
# from torch.utils.data import DataLoader
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support
# from sklearn.utils.class_weight import compute_class_weight
# import numpy as np
# from tqdm import tqdm

# # 确保项目根在 path 中
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from src.dataset_raw import AccidentRawDataset
# from src.model_raw_mtl import AccidentRawMTL


# def train_one_epoch(model, train_loader, opt, device, criterion_cause, criterion_sev, alpha=0.5):
#     model.train()
#     total_loss = 0.0
#     n = 0
#     pbar = tqdm(train_loader, desc="Training", leave=False)
#     for x, y_cause, y_sev in pbar:
#         x = x.to(device)
#         y_cause = y_cause.to(device)
#         y_sev = y_sev.to(device)
#         opt.zero_grad()
#         cause_logits, severity_logits = model(x)
#         loss_cause = criterion_cause(cause_logits, y_cause)
#         loss_sev = criterion_sev(severity_logits, y_sev)
#         loss = alpha * loss_cause + (1 - alpha) * loss_sev
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#         opt.step()
#         total_loss += loss.item() * x.size(0)
#         n += x.size(0)
#         pbar.set_postfix({"loss": f"{loss.item():.4f}"})
#     return total_loss / max(n, 1)


# @torch.no_grad()
# def evaluate(model, loader, device):
#     model.eval()
#     cause_preds, cause_true = [], []
#     sev_preds, sev_true = [], []
#     pbar = tqdm(loader, desc="Evaluating", leave=False)
#     for x, y_cause, y_sev in pbar:
#         x = x.to(device)
#         cause_logits, severity_logits = model(x)
#         cause_preds.extend(cause_logits.argmax(1).cpu().tolist())
#         cause_true.extend(y_cause.cpu().tolist())
#         sev_preds.extend(severity_logits.argmax(1).cpu().tolist())
#         sev_true.extend(y_sev.cpu().tolist())
#     acc_cause = accuracy_score(cause_true, cause_preds)
#     acc_sev = accuracy_score(sev_true, sev_preds)
#     p_c, r_c, f1_c, _ = precision_recall_fscore_support(cause_true, cause_preds, average="weighted", zero_division=0)
#     p_s, r_s, f1_s, _ = precision_recall_fscore_support(sev_true, sev_preds, average="weighted", zero_division=0)
#     return {
#         "acc_cause": acc_cause,
#         "acc_severity": acc_sev,
#         "f1_cause": f1_c,
#         "f1_severity": f1_s,
#         "precision_cause": p_c,
#         "recall_cause": r_c,
#         "precision_severity": p_s,
#         "recall_severity": r_s,
#     }


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--data_dir", type=str, default="Data/processed")
#     parser.add_argument("--batch_size", type=int, default=64)
#     parser.add_argument("--epochs", type=int, default=30)
#     parser.add_argument("--lr", type=float, default=1e-3)
#     parser.add_argument("--emb_dim", type=int, default=128)
#     parser.add_argument("--n_heads", type=int, default=4)
#     parser.add_argument("--n_layers", type=int, default=2)
#     parser.add_argument("--alpha", type=float, default=0.6, help="loss = alpha*cause + (1-alpha)*severity，致因任务权重")
#     parser.add_argument("--no_class_weight", action="store_true", help="不使用类别权重（默认对致因使用 balanced 权重）")
#     parser.add_argument("--save", type=str, default="checkpoints/raw_mtl.pt")
#     parser.add_argument("--device", type=str, default=None, help="Device: 'cuda' or 'cuda:0' (default: auto-detect GPU)")
#     parser.add_argument("--force_cpu", action="store_true", help="Force CPU (not recommended)")
#     args = parser.parse_args()

#     # 设备选择：优先GPU
#     if args.force_cpu:
#         device = torch.device("cpu")
#         print("[WARNING] 强制使用 CPU（训练会很慢）")
#     elif args.device:
#         device = torch.device(args.device)
#     else:
#         if torch.cuda.is_available():
#             device = torch.device("cuda")
#             print(f"[OK] 检测到 GPU: {torch.cuda.get_device_name(0)}")
#             print(f"     CUDA 版本: {torch.version.cuda}")
#         else:
#             print("[ERROR] 未检测到 GPU！训练将使用 CPU（非常慢）")
#             print("    如果确定有 GPU，请检查：")
#             print("    1. 是否安装了 GPU 版本的 PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu118")
#             print("    2. 是否安装了 NVIDIA 驱动")
#             print("    3. 运行 nvidia-smi 查看 GPU 状态")
#             device = torch.device("cpu")
    
#     print(f"[INFO] 使用设备: {device}")
#     if device.type == "cuda":
#         print(f"       显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

#     print("\n[INFO] 加载数据集...")
#     train_ds = AccidentRawDataset("train", args.data_dir)
#     val_ds = AccidentRawDataset("val", args.data_dir)
#     num_features = train_ds.num_features
#     num_causes = train_ds.num_causes
#     num_severity = train_ds.num_severity
#     print(f"       训练集: {len(train_ds)} 样本")
#     print(f"       验证集: {len(val_ds)} 样本")
#     print(f"       特征维度: {num_features}")
#     print(f"       事故致因类别数: {num_causes}")
#     print(f"       严重度类别数: {num_severity}")

#     # 计算致因类别权重（缓解不平衡）
#     cause_labels = [train_ds.samples[i][1] for i in range(len(train_ds))]
#     cause_labels_arr = np.array(cause_labels)
#     classes = np.unique(cause_labels_arr)
#     class_weights = compute_class_weight("balanced", classes=classes, y=cause_labels_arr)
#     cause_weights = torch.ones(num_causes, dtype=torch.float32)
#     for i, c in enumerate(classes):
#         cause_weights[c] = float(class_weights[i])
#     if not args.no_class_weight:
#         cause_weights = cause_weights.to(device)
#         print(f"       [INFO] 致因使用类别权重 (balanced)")

#     train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
#     val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

#     print("\n[INFO] 构建模型...")
#     model = AccidentRawMTL(
#         num_features=num_features,
#         emb_dim=args.emb_dim,
#         n_heads=args.n_heads,
#         n_layers=args.n_layers,
#         num_causes=num_causes,
#         num_severity=num_severity,
#     )
#     model.to(device)
    
#     # 计算参数量
#     total_params = sum(p.numel() for p in model.parameters())
#     trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"       总参数量: {total_params:,}")
#     print(f"       可训练参数: {trainable_params:,}")
    
#     opt = torch.optim.Adam(model.parameters(), lr=args.lr)
#     criterion_cause = torch.nn.CrossEntropyLoss(weight=cause_weights if not args.no_class_weight else None)
#     criterion_sev = torch.nn.CrossEntropyLoss()
    
#     print(f"\n[INFO] 开始训练 (epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr})")
#     print("=" * 80)

#     best_val_acc = 0.0
#     for epoch in range(1, args.epochs + 1):
#         loss = train_one_epoch(model, train_loader, opt, device, criterion_cause, criterion_sev, alpha=args.alpha)
#         metrics = evaluate(model, val_loader, device)
        
#         # 详细输出
#         print(
#             f"Epoch {epoch:3d}/{args.epochs} | "
#             f"Train Loss: {loss:.4f} | "
#             f"Val - 致因: Acc={metrics['acc_cause']:.4f} F1={metrics['f1_cause']:.4f} | "
#             f"严重度: Acc={metrics['acc_severity']:.4f} F1={metrics['f1_severity']:.4f}"
#         )
        
#         if metrics["acc_cause"] + metrics["acc_severity"] > best_val_acc:
#             best_val_acc = metrics["acc_cause"] + metrics["acc_severity"]
#             os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
#             torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, args.save)
#             print(f"  [SAVED] 保存最佳模型 -> {args.save}")

#     print("=" * 80)
#     print(f"[DONE] 训练完成！最佳模型保存在: {args.save}")


# if __name__ == "__main__":
#     main()

# train_raw_mtl_with_cause_text.py
# 基于你现有的 train_raw_mtl.py 直接增强：
# 1) 读取 Data/Train_Accident_Cause_Codes.xls 作为对照表
# 2) 在验证集评估时额外输出“致因文本 = Title + ' - ' + Category”
# 3) 可选：导出验证集预测结果 CSV（含 cause_id 与 cause_text）
#
# 用法示例：
#   python train_raw_mtl_with_cause_text.py --epochs 30 --export_val_preds results/val_preds.csv

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm

# ===== 新增依赖：pandas（用于读 xls）=====
import pandas as pd

# 确保项目根在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_raw import AccidentRawDataset
from src.model_raw_mtl import AccidentRawMTL
from src.model_raw_mtl_ablation import AccidentRawMTLAblation, TabularMTLAblationConfig


def load_cause_lookup(xls_path: str) -> dict:
    """
    读取 Train_Accident_Cause_Codes.xls
    输出: cause_id(int) -> "Title - Category"
    兼容：
      - 多个 sheet：自动找到有数据的 sheet
      - Code 各种脏格式：101 / 101.0 / " 101 " / "101-xx" / "Code:101"
      - 空行、NaN 自动过滤
    """
    import os
    import re
    import pandas as pd

    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"[ERROR] 找不到致因对照表：{xls_path}")

    # 1) 读取所有 sheet，挑出真正有数据的一张
    xls = pd.ExcelFile(xls_path)  # xls 会用 xlrd 引擎（你已安装 xlrd）
    best_df = None
    best_sheet = None
    best_valid = -1

    print(f"[DEBUG] Excel sheets: {xls.sheet_names}")

    for sh in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sh)

        # 标准化列名（去空格）
        df.columns = [str(c).strip() for c in df.columns]

        # 需要这些列
        required = {"Code", "Title", "Category"}
        if not required.issubset(set(df.columns)):
            continue

        # 计算有效行数：Code/Title/Category 至少不全空
        valid_mask = (
            df["Code"].notna()
            & df["Title"].notna()
            & df["Category"].notna()
        )
        valid_cnt = int(valid_mask.sum())

        if valid_cnt > best_valid:
            best_valid = valid_cnt
            best_df = df
            best_sheet = sh

    if best_df is None:
        raise ValueError(
            f"[ERROR] 所有sheet里都没找到同时包含 Code/Title/Category 的表。\n"
            f"请确认 xls 里确实有这些列。"
        )

    print(f"[INFO] 选中sheet: {best_sheet}, 有效行(非空): {best_valid}")
    print(f"[DEBUG] Excel列名: {list(best_df.columns)}")

    # 2) 构建映射：Code -> "Title - Category"
    lookup = {}

    def parse_code(v):
        """把各种脏 Code 解析成 int；解析失败返回 None"""
        if v is None:
            return None
        # pandas 读到的 NaN
        try:
            if pd.isna(v):
                return None
        except Exception:
            pass

        # 若本来就是数字/浮点
        if isinstance(v, (int,)):
            return int(v)
        if isinstance(v, (float,)):
            # 例如 101.0
            if v != v:
                return None
            return int(v)

        s = str(v).strip()
        if s == "":
            return None

        # 直接纯数字
        if s.isdigit():
            return int(s)

        # 从字符串里提取第一段数字（比如 "101-xx", "Code: 101", "101 (something)"）
        m = re.search(r"\d+", s)
        if not m:
            return None
        return int(m.group(0))

    for _, row in best_df.iterrows():
        cid = parse_code(row.get("Code"))
        if cid is None:
            continue

        title = str(row.get("Title", "")).strip()
        cat = str(row.get("Category", "")).strip()

        # 三者必须都有意义
        if title == "" or title.lower() == "nan":
            continue
        if cat == "" or cat.lower() == "nan":
            continue

        lookup[cid] = f"{title} - {cat}"

    if len(lookup) == 0:
        # 额外给你一段强诊断：看看前 10 行 Code 到底长啥样
        preview = best_df[["Code", "Title", "Category"]].head(10).to_dict(orient="records")
        raise ValueError(
            f"[ERROR] 映射仍为空：可能 Code 全部无法解析成数字，或 Title/Category 全为空。\n"
            f"选中sheet={best_sheet}, 前10行预览(原始值)：{preview}\n"
            f"请把这段预览贴给我，我可以按你真实格式再定制解析规则。"
        )

    # 打印样例，确认你想要的 Title+Category 输出格式
    sample_items = list(lookup.items())[:5]
    print(f"[INFO] 成功加载致因映射 {len(lookup)} 条，示例：")
    for k, v in sample_items:
        print(f"  {k} -> {v}")

    return lookup

def train_one_epoch(model, train_loader, opt, device, criterion_cause, criterion_sev, alpha=0.5):
    model.train()
    total_loss = 0.0
    n = 0
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for x, y_cause, y_sev in pbar:
        x = x.to(device)
        y_cause = y_cause.to(device)
        y_sev = y_sev.to(device)
        opt.zero_grad()
        cause_logits, severity_logits = model(x)
        loss_cause = criterion_cause(cause_logits, y_cause)
        loss_sev = criterion_sev(severity_logits, y_sev)
        loss = alpha * loss_cause + (1 - alpha) * loss_sev
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, cause_lookup: dict | None = None, export_path: str | None = None):
    """
    - 返回数值评估指标（和你原脚本一致）
    - 额外：如果提供 cause_lookup，会计算并返回部分文本示例
    - 可选：export_path 不为空时，导出验证集预测结果（cause_id, cause_text, severity_id）
    """
    model.eval()
    cause_preds, cause_true = [], []
    sev_preds, sev_true = [], []

    # 如果需要导出，就收集文本
    export_rows = []

    pbar = tqdm(loader, desc="Evaluating", leave=False)
    for x, y_cause, y_sev in pbar:
        x = x.to(device)
        cause_logits, severity_logits = model(x)

        batch_cause_pred = cause_logits.argmax(1).cpu().tolist()
        batch_sev_pred = severity_logits.argmax(1).cpu().tolist()

        cause_preds.extend(batch_cause_pred)
        cause_true.extend(y_cause.cpu().tolist())
        sev_preds.extend(batch_sev_pred)
        sev_true.extend(y_sev.cpu().tolist())

        if export_path is not None:
            for cid, sid in zip(batch_cause_pred, batch_sev_pred):
                if cause_lookup is None:
                    cause_text = str(cid)
                else:
                    cause_text = cause_lookup.get(int(cid), "Unknown Cause")
                export_rows.append({"cause_id": int(cid), "cause_text": cause_text, "severity_id": int(sid)})

    acc_cause = accuracy_score(cause_true, cause_preds)
    acc_sev = accuracy_score(sev_true, sev_preds)
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(cause_true, cause_preds, average="weighted", zero_division=0)
    p_s, r_s, f1_s, _ = precision_recall_fscore_support(sev_true, sev_preds, average="weighted", zero_division=0)

    # 导出 CSV（如果需要）
    preview_texts = None
    if export_path is not None:
        os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)
        df_out = pd.DataFrame(export_rows)
        df_out.to_csv(export_path, index=False, encoding="utf-8-sig")

        # 给一个小预览（前 10 条）
        preview_texts = df_out.head(10).to_dict(orient="records")

    return {
        "acc_cause": acc_cause,
        "acc_severity": acc_sev,
        "f1_cause": f1_c,
        "f1_severity": f1_s,
        "precision_cause": p_c,
        "recall_cause": r_c,
        "precision_severity": p_s,
        "recall_severity": r_s,
        "val_preview_rows": preview_texts,  # None 或前 10 条（带 cause_text）
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Data/processed")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.6, help="loss = alpha*cause + (1-alpha)*severity，致因任务权重")
    parser.add_argument("--no_class_weight", action="store_true", help="不使用类别权重（默认对致因使用 balanced 权重）")
    parser.add_argument("--save", type=str, default="checkpoints/raw_mtl.pt")
    parser.add_argument("--device", type=str, default=None, help="Device: 'cuda' or 'cuda:0' (default: auto-detect GPU)")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU (not recommended)")

    # ===== 新增参数：致因对照表路径 + 导出预测结果 =====
    parser.add_argument(
        "--cause_code_xls",
        type=str,
        default="Data/Train_Accident_Cause_Codes.xls",
        help="事故致因对照表（xls）路径，用于把 cause_id 映射成 'Title - Category'",
    )
    parser.add_argument(
        "--export_val_preds",
        type=str,
        default=None,
        help="若提供路径，则导出验证集预测结果 CSV（含 cause_text），例如 results/val_preds.csv",
    )

    # ===== 消融：表格 MTL 标准模块开关（论文常用对比）=====
    parser.add_argument(
        "--mtl_ablation",
        action="store_true",
        help="使用 AccidentRawMTLAblation（可关位置编码/Transformer/换池化等），否则为原始 AccidentRawMTL",
    )
    parser.add_argument("--abl_no_pos", action="store_true", help="消融：去掉正弦位置编码")
    parser.add_argument(
        "--abl_transformer_layers",
        type=int,
        default=None,
        help="消融：Transformer 层数；0=仅投影+池化+头；默认与 --n_layers 相同",
    )
    parser.add_argument(
        "--abl_pooling",
        type=str,
        default="mean",
        choices=["mean", "max", "cls"],
        help="消融：序列池化方式（cls 为可学习 prefix token）",
    )
    parser.add_argument(
        "--abl_pre_head_ln",
        action="store_true",
        help="消融：池化后、分类双头前加 LayerNorm",
    )

    args = parser.parse_args()

    # 设备选择：优先GPU
    if args.force_cpu:
        device = torch.device("cpu")
        print("[WARNING] 强制使用 CPU（训练会很慢）")
    elif args.device:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"[OK] 检测到 GPU: {torch.cuda.get_device_name(0)}")
            print(f"     CUDA 版本: {torch.version.cuda}")
        else:
            print("[WARNING] 未检测到 GPU，训练将使用 CPU")
            device = torch.device("cpu")

    print(f"[INFO] 使用设备: {device}")
    if device.type == "cuda":
        print(f"       显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # ===== 读取致因对照表（Title + Category）=====
    print("\n[INFO] 加载致因对照表（用于展示 Title - Category）...")
    cause_lookup = load_cause_lookup(args.cause_code_xls)
    print(f"       映射条目数: {len(cause_lookup)}")
    # 打印 3 条示例
    sample_keys = sorted(list(cause_lookup.keys()))[:3]
    for k in sample_keys:
        print(f"       示例 {k} -> {cause_lookup[k]}")

    print("\n[INFO] 加载数据集...")
    train_ds = AccidentRawDataset("train", args.data_dir)
    val_ds = AccidentRawDataset("val", args.data_dir)
    num_features = train_ds.num_features
    num_causes = train_ds.num_causes
    num_severity = train_ds.num_severity
    print(f"       训练集: {len(train_ds)} 样本")
    print(f"       验证集: {len(val_ds)} 样本")
    print(f"       特征维度: {num_features}")
    print(f"       事故致因类别数: {num_causes}")
    print(f"       严重度类别数: {num_severity}")

    # 计算致因类别权重（缓解不平衡）
    cause_labels = [train_ds.samples[i][1] for i in range(len(train_ds))]
    cause_labels_arr = np.array(cause_labels)
    classes = np.unique(cause_labels_arr)
    class_weights = compute_class_weight("balanced", classes=classes, y=cause_labels_arr)
    cause_weights = torch.ones(num_causes, dtype=torch.float32)
    for i, c in enumerate(classes):
        cause_weights[c] = float(class_weights[i])

    if not args.no_class_weight:
        cause_weights = cause_weights.to(device)
        print(f"       [INFO] 致因使用类别权重 (balanced)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print("\n[INFO] 构建模型...")
    if args.mtl_ablation:
        tl = args.abl_transformer_layers if args.abl_transformer_layers is not None else args.n_layers
        ab_cfg = TabularMTLAblationConfig(
            use_pos_encoding=not args.abl_no_pos,
            transformer_layers=tl,
            pooling=args.abl_pooling,
            pre_head_layernorm=args.abl_pre_head_ln,
            dropout=0.1,
        )
        print(f"       [ABLATION] TabularMTLAblationConfig={ab_cfg.to_dict()}")
        checkpoint_extra = {
            "model_type": "AccidentRawMTLAblation",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "ablation": ab_cfg.to_dict(),
        }
        model = AccidentRawMTLAblation(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            num_causes=num_causes,
            num_severity=num_severity,
            cfg=ab_cfg,
        )
    else:
        checkpoint_extra = {
            "model_type": "AccidentRawMTL",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
        }
        model = AccidentRawMTL(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            num_causes=num_causes,
            num_severity=num_severity,
        )
    model.to(device)

    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       总参数量: {total_params:,}")
    print(f"       可训练参数: {trainable_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion_cause = torch.nn.CrossEntropyLoss(weight=cause_weights if not args.no_class_weight else None)
    criterion_sev = torch.nn.CrossEntropyLoss()

    print(f"\n[INFO] 开始训练 (epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr})")
    print("=" * 90)

    best_val_score = -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device, criterion_cause, criterion_sev, alpha=args.alpha)

        # 每个 epoch 都评估；如果你只想最终导出一次，把 export_val_preds 移到训练结束后也行
        metrics = evaluate(
            model,
            val_loader,
            device,
            cause_lookup=cause_lookup,
            export_path=args.export_val_preds,  # 传了就导出
        )

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {loss:.4f} | "
            f"Val - 致因: Acc={metrics['acc_cause']:.4f} F1={metrics['f1_cause']:.4f} | "
            f"严重度: Acc={metrics['acc_severity']:.4f} F1={metrics['f1_severity']:.4f}"
        )

        # 如果导出了，给一段可读预览（前 10 条）
        if args.export_val_preds and metrics["val_preview_rows"] is not None:
            print(f"  [EXPORT] 已导出验证集预测 -> {args.export_val_preds}")
            print("  预览（前10条，cause_text = Title - Category）：")
            for row in metrics["val_preview_rows"]:
                print(f"    cause_id={row['cause_id']:<4d} | {row['cause_text']} | severity_id={row['severity_id']}")

        # 保存最优：这里用两个任务 acc 之和做一个简单综合分数
        val_score = metrics["acc_cause"] + metrics["acc_severity"]
        if val_score > best_val_score:
            best_val_score = val_score
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "extra": checkpoint_extra,
                },
                args.save,
            )
            print(f"  [SAVED] 保存最佳模型 -> {args.save}")

    print("=" * 90)
    print(f"[DONE] 训练完成！最佳模型保存在: {args.save}")


if __name__ == "__main__":
    main()

# 说明：
# - 你原始训练脚本结构/逻辑保持一致，只加了“致因对照表映射 + 导出/展示”层
# - 你的原始脚本路径与结构参考：train_raw_mtl.py :contentReference[oaicite:0]{index=0}