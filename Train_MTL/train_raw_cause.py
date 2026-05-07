# train_raw_cause.py
# Single-task training: Accident Cause Classification (using the existing dataset/model in your project)
# - Uses src.dataset_raw.AccidentRawDataset (returns x, y_cause, y_sev)
# - Uses src.model_raw_mtl.AccidentRawMTL (we only optimize the cause head)
# - Optionally loads Data/Train_Accident_Cause_Codes.xls and exports val predictions with "Title - Category"
#
# Example:
#   python train_raw_cause.py --epochs 30 --export_val_preds results/val_cause_preds.csv
#   python train_raw_cause.py --epochs 30 --cause_code_xls Data/Train_Accident_Cause_Codes.xls

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, top_k_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm
import pandas as pd

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_raw import AccidentRawDataset
from src.model_single import CauseModel
from src.model_single_ablation import CauseModelAblation, SingleTaskAblationConfig


def load_cause_lookup(xls_path: str) -> dict[int, str]:
    """
    Load mapping: cause_code -> "Title - Category"
    Supports:
      - multiple sheets (auto picks the best one)
      - messy Code cells (101 / 101.0 / " 101 " / "101-xx" / "Code:101")
    Your file columns (from your debug): Code, Description, Category, Title
    """
    import re

    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"[ERROR] cause code table not found: {xls_path}")

    xls = pd.ExcelFile(xls_path)
    best_df, best_sheet, best_valid = None, None, -1

    print(f"[DEBUG] Excel sheets: {xls.sheet_names}")
    for sh in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sh)
        df.columns = [str(c).strip() for c in df.columns]
        required = {"Code", "Title", "Category"}
        if not required.issubset(set(df.columns)):
            continue
        valid = (df["Code"].notna() & df["Title"].notna() & df["Category"].notna()).sum()
        valid = int(valid)
        if valid > best_valid:
            best_df, best_sheet, best_valid = df, sh, valid

    if best_df is None:
        raise ValueError(f"[ERROR] Cannot find columns Code/Title/Category in any sheet of {xls_path}")

    print(f"[INFO] Using sheet: {best_sheet}, non-empty rows: {best_valid}")
    print(f"[DEBUG] Columns: {list(best_df.columns)}")

    def parse_code(v):
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except Exception:
            pass

        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            if v != v:
                return None
            return int(v)

        s = str(v).strip()
        if not s:
            return None
        if s.isdigit():
            return int(s)
        m = re.search(r"\d+", s)
        if not m:
            return None
        return int(m.group(0))

    lookup: dict[int, str] = {}
    for _, row in best_df.iterrows():
        cid = parse_code(row.get("Code"))
        if cid is None:
            continue
        title = str(row.get("Title", "")).strip()
        cat = str(row.get("Category", "")).strip()
        if not title or title.lower() == "nan":
            continue
        if not cat or cat.lower() == "nan":
            continue
        lookup[cid] = f"{title} - {cat}"

    if not lookup:
        preview = best_df[["Code", "Title", "Category"]].head(10).to_dict(orient="records")
        raise ValueError(
            f"[ERROR] cause lookup is empty. First 10 rows preview:\n{preview}\n"
            f"Please check the Code/Title/Category cells."
        )

    print(f"[INFO] Loaded cause lookup: {len(lookup)} entries. Examples:")
    for k, v in list(lookup.items())[:5]:
        print(f"  {k} -> {v}")
    return lookup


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


def train_one_epoch(model, loader, opt, device, criterion):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc="Training(cause)", leave=False)
    for x, y_cause, _y_sev in pbar:
        x = x.to(device)
        y_cause = y_cause.to(device)
        opt.zero_grad()
        out = model(x)
        # support both single‑task and MTL outputs
        cause_logits = out if not isinstance(out, tuple) else out[0]
        loss = criterion(cause_logits, y_cause)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += float(loss.item()) * x.size(0)
        n += x.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / max(n, 1)


class FocalLoss(torch.nn.Module):
    """Simple Focal Loss for multi-class classification."""
    def __init__(self, gamma=2.0, weight=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = torch.nn.functional.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        p_t = torch.exp(-ce)
        loss = (1 - p_t) ** self.gamma * ce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


@torch.no_grad()
def evaluate(model, loader, device, num_causes: int, cause_lookup=None, export_path=None, topk=(3, 5)):
    model.eval()
    preds, true = [], []
    probs_all = []  # for top-k
    export_rows = []

    pbar = tqdm(loader, desc="Evaluating(cause)", leave=False)
    for x, y_cause, _y_sev in pbar:
        x = x.to(device)
        out = model(x)
        logits = out if not isinstance(out, tuple) else out[0]
        prob = torch.softmax(logits / 0.8, dim=1).cpu().numpy()
        pred = prob.argmax(1).tolist()

        preds.extend(pred)
        true.extend(y_cause.cpu().tolist())
        probs_all.append(prob)

        if export_path is not None:
            for cid in pred:
                if cause_lookup is None:
                    txt = str(int(cid))
                else:
                    # IMPORTANT: here cid is the CLASS INDEX used in training.
                    # If your training label indexes equal to FRA "Code", mapping works directly.
                    # If not, you should export the "raw code" alongside in preprocessing.
                    txt = cause_lookup.get(int(cid), "Unknown Cause")
                export_rows.append({"cause_id": int(cid), "cause_text": txt})

    acc = accuracy_score(true, preds)
    p, r, f1, _ = precision_recall_fscore_support(true, preds, average="weighted", zero_division=0)

    # Top-k accuracy (use probability matrix)
    probs_all = np.concatenate(probs_all, axis=0)
    topk_metrics = {}
    for k in topk:
        try:
            topk_metrics[f"top{k}_acc"] = float(top_k_accuracy_score(true, probs_all, k=k, labels=list(range(num_causes))))
        except Exception:
            topk_metrics[f"top{k}_acc"] = None

    preview = None
    if export_path is not None:
        os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)
        pd.DataFrame(export_rows).to_csv(export_path, index=False, encoding="utf-8-sig")
        preview = export_rows[:10]

    out = {"acc": acc, "f1": f1, "precision": p, "recall": r, "export_preview": preview}
    out.update(topk_metrics)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Data/processed")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--use_sampler", action="store_true", help="Use WeightedRandomSampler to oversample rare classes")
    parser.add_argument("--focal_gamma", type=float, default=0.0, help="Use Focal Loss if >0 (gamma value)")
    parser.add_argument("--class_weight_max", type=float, default=10.0, help="Max cap for computed class weight to avoid extreme values")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop training early if Val Acc does not improve for this many epochs (0=disable)",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--no_class_weight", action="store_true", help="Disable balanced class weights for cause")
    parser.add_argument("--save", type=str, default="checkpoints/raw_cause.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--abl_model", action="store_true", help="Use single-task ablation model instead of standard CauseModel")
    parser.add_argument("--abl_no_pos", action="store_true", help="Ablation: disable positional encoding")
    parser.add_argument("--abl_transformer_layers", type=int, default=None, help="Ablation: transformer layers (0 means no transformer blocks)")
    parser.add_argument("--abl_pooling", type=str, default="mean", choices=["mean", "max", "cls"], help="Ablation: pooling strategy")
    parser.add_argument("--abl_pre_head_ln", action="store_true", help="Ablation: add LayerNorm before classification head")
    parser.add_argument(
        "--abl_addon",
        type=str,
        default="none",
        choices=["none", "cnn", "bigru", "cbam"],
        help="Ablation: add module after Transformer (cbam = channel+spatial attention on sequence)",
    )
    parser.add_argument("--abl_cnn_kernel", type=int, default=3, help="Ablation: CNN kernel size when abl_addon=cnn (odd integer)")
    parser.add_argument("--abl_bigru_layers", type=int, default=1, help="Ablation: BiGRU layers when abl_addon=bigru")

    # cause text mapping + export
    parser.add_argument("--cause_code_xls", type=str, default="Data/Train_Accident_Cause_Codes.xls")
    parser.add_argument("--export_val_preds", type=str, default=None, help="Export val cause predictions CSV")

    args = parser.parse_args()
    device = pick_device(args)
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"       VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # Load dataset
    print("\n[INFO] Loading dataset...")
    train_ds = AccidentRawDataset("train", args.data_dir)
    val_ds = AccidentRawDataset("val", args.data_dir)
    num_features = train_ds.num_features
    num_causes = train_ds.num_causes
    num_severity = train_ds.num_severity
    print(f"       Train: {len(train_ds)} | Val: {len(val_ds)}")
    print(f"       num_features={num_features} | num_causes={num_causes} | num_severity={num_severity}")

    # Heuristic: for very coarse grouping (e.g. 5 big classes),
    # excessive re-balancing (class weights + sampler) often hurts Top-1 accuracy.
    # When num_causes is small, default to *no* extra balancing unless user overrides.
    is_coarse_grouping = num_causes <= 6

    # Cause class weights
    cause_weights = None
    if not args.no_class_weight and not is_coarse_grouping:
        cause_labels = [train_ds.samples[i][1] for i in range(len(train_ds))]
        y = np.array(cause_labels)
        classes = np.unique(y)
        w = compute_class_weight("balanced", classes=classes, y=y)
        cause_weights = torch.ones(num_causes, dtype=torch.float32)
        for i, c in enumerate(classes):
            cause_weights[int(c)] = float(w[i])
        # Clip extreme weights to improve stability
        if args.class_weight_max is not None and args.class_weight_max > 0:
            cause_weights = torch.clamp(cause_weights, max=float(args.class_weight_max))
        cause_weights = cause_weights.to(device)
        print("       [INFO] Using balanced class weights for cause")
    elif is_coarse_grouping:
        print("       [INFO] coarse grouping detected (num_causes<=6), using unweighted loss by default")

    # Model (reuse MTL model; we only optimize cause)
    print("\n[INFO] Building single-task cause model...")
    if args.abl_model:
        tl = args.abl_transformer_layers if args.abl_transformer_layers is not None else args.n_layers
        ab_cfg = SingleTaskAblationConfig(
            use_pos_encoding=not args.abl_no_pos,
            transformer_layers=tl,
            pooling=args.abl_pooling,
            pre_head_layernorm=args.abl_pre_head_ln,
            addon_module=args.abl_addon,
            cnn_kernel_size=args.abl_cnn_kernel,
            bigru_layers=args.abl_bigru_layers,
            dropout=0.1,
        )
        print(f"       [ABLATION] SingleTaskAblationConfig={ab_cfg.to_dict()}")
        ck_extra = {
            "model_type": "CauseModelAblation",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "ablation": ab_cfg.to_dict(),
        }
        model = CauseModelAblation(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            num_causes=num_causes,
            cfg=ab_cfg,
        ).to(device)
    else:
        ck_extra = {
            "model_type": "CauseModel",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
        }
        model = CauseModel(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            num_causes=num_causes,
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"       Params: {total_params:,}")

    # Prepare sampler or shuffle
    train_loader = None
    if args.use_sampler and not is_coarse_grouping:
        # compute per-sample weights: inverse of class frequency
        label_counts = {}
        for lab in cause_labels:
            label_counts[lab] = label_counts.get(lab, 0) + 1
        sample_weights = [1.0 / label_counts[train_ds.samples[i][1]] for i in range(len(train_ds))]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
        print("       [INFO] Using WeightedRandomSampler for training")
    else:
        if args.use_sampler and is_coarse_grouping:
            print("       [INFO] coarse grouping: ignoring --use_sampler (using simple shuffle)")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Simple LR scheduler: if Val Acc plateaus, reduce LR to refine
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=True,
    )
    if args.focal_gamma and args.focal_gamma > 0.0:
        criterion = FocalLoss(gamma=args.focal_gamma, weight=cause_weights)
        print(f"       [INFO] Using Focal Loss (gamma={args.focal_gamma})")
    else:
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Optional cause lookup (for export only)
    cause_lookup = None
    if args.export_val_preds is not None:
        print("\n[INFO] Loading cause lookup for export (Title - Category)...")
        cause_lookup = load_cause_lookup(args.cause_code_xls)

    print(f"\n[INFO] Start training cause-only (epochs={args.epochs}, bs={args.batch_size}, lr={args.lr})")
    print("=" * 90)

    best = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device, criterion)
        metrics = evaluate(
            model,
            val_loader,
            device,
            num_causes=num_causes,
            cause_lookup=cause_lookup,
            export_path=args.export_val_preds,
            # For very small class counts, Top-k with k>=num_classes is meaningless
            topk=(3,) if num_causes <= 5 else (3, 5),
        )
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss={loss:.4f} | "
            f"Val Acc={metrics['acc']:.4f} F1={metrics['f1']:.4f} "
            f"Top3={metrics.get('top3_acc')} Top5={metrics.get('top5_acc')}"
        )

        # Step LR scheduler on validation accuracy
        scheduler.step(metrics["acc"])

        # Save best by Acc (you can switch to F1 if you prefer)
        if metrics["acc"] > best:
            best = metrics["acc"]
            best_epoch = epoch
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics, "extra": ck_extra}, args.save)
            print(f"  [SAVED] Best cause model -> {args.save}")
        else:
            epochs_no_improve += 1

        # Early stopping based on Val Acc
        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"[EARLY STOP] No Val Acc improvement for {epochs_no_improve} epochs "
                f"(best={best:.4f} at epoch {best_epoch})."
            )
            break

    print("=" * 90)
    print(f"[DONE] Cause-only training finished. Best checkpoint: {args.save} (best Val Acc={best:.4f} at epoch {best_epoch})")


if __name__ == "__main__":
    main()
