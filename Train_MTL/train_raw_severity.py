# train_raw_severity.py
# Single-task training: Severity Prediction
# - Uses src.dataset_raw.AccidentRawDataset (returns x, y_cause, y_sev)
# - Uses src.model_raw_mtl.AccidentRawMTL (we only optimize the severity head)

import os
import sys
import argparse
import random
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_raw import AccidentRawDataset
from src.model_single import SeverityModel
from src.model_single_ablation import SeverityModelAblation, SingleTaskAblationConfig


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 可重复性（会稍微慢一点，但更稳定）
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


def train_one_epoch(model, loader, opt, device, criterion, amp: bool = False, scaler=None):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc="Training(severity)", leave=False)

    for x, _y_cause, y_sev in pbar:
        x = x.to(device)
        y_sev = y_sev.to(device)

        opt.zero_grad(set_to_none=True)

        if amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                out = model(x)
                # single-task returns logits; if multi-task, it will be tuple
                sev_logits = out if not isinstance(out, tuple) else out[1]
                loss = criterion(sev_logits, y_sev)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(x)
            sev_logits = out if not isinstance(out, tuple) else out[1]
            loss = criterion(sev_logits, y_sev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        total_loss += float(loss.item()) * x.size(0)
        n += x.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, num_severity: int, export_cm: bool = False):
    model.eval()
    preds, true = [], []
    pbar = tqdm(loader, desc="Evaluating(severity)", leave=False)

    for x, _y_cause, y_sev in pbar:
        x = x.to(device)
        out = model(x)
        sev_logits = out if not isinstance(out, tuple) else out[1]
        pred = sev_logits.argmax(1).cpu().tolist()
        preds.extend(pred)
        true.extend(y_sev.cpu().tolist())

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
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)

    parser.add_argument("--save", type=str, default="checkpoints/raw_severity.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--export_cm", action="store_true", help="Print confusion matrix each epoch")
    parser.add_argument("--abl_model", action="store_true", help="Use single-task ablation model instead of standard SeverityModel")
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

    # ✅ 新增：早停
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

    # ✅ 新增：可选类别权重（建议 severity 不平衡时打开）
    parser.add_argument("--use_class_weight", action="store_true", help="Use balanced class weights for severity loss")

    # ✅ 新增：AMP
    parser.add_argument("--amp", action="store_true", help="Use mixed precision training (CUDA only)")

    # ✅ 新增：随机种子
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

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

    # Model (reuse MTL model; optimize severity)
    print("\n[INFO] Building single-task severity model...")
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
            "model_type": "SeverityModelAblation",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "ablation": ab_cfg.to_dict(),
        }
        model = SeverityModelAblation(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            num_severity=num_severity,
            cfg=ab_cfg,
        ).to(device)
    else:
        ck_extra = {
            "model_type": "SeverityModel",
            "emb_dim": args.emb_dim,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
        }
        model = SeverityModel(
            num_features=num_features,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            num_severity=num_severity,
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"       Params: {total_params:,}")

    # Loss (optional class weights)
    sev_weights = None
    if args.use_class_weight:
        # 从 train_ds.samples 里取 severity label（dataset里已有 samples: (x, y_cause, y_sev) 的索引结构）
        sev_labels = [train_ds.samples[i][2] for i in range(len(train_ds))]
        y = np.array(sev_labels)
        classes = np.unique(y)
        w = compute_class_weight("balanced", classes=classes, y=y)
        sev_weights = torch.ones(num_severity, dtype=torch.float32)
        for i, c in enumerate(classes):
            sev_weights[int(c)] = float(w[i])
        sev_weights = sev_weights.to(device)
        print("       [INFO] Using balanced class weights for severity:", sev_weights.detach().cpu().numpy().tolist())

    criterion = torch.nn.CrossEntropyLoss(weight=sev_weights)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ✅ LR scheduler：plateau就降lr
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=False,
    )

    # DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    print(f"\n[INFO] Start training severity-only (epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, monitor={args.monitor})")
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

        # scheduler step on monitored metric
        scheduler.step(monitor_val)

        # save best
        if monitor_val > best + 1e-6:
            best = monitor_val
            best_epoch = epoch
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics, "extra": ck_extra}, args.save)
            print(f"  [SAVED] Best severity model -> {args.save} (best {args.monitor}={best:.4f})")
        else:
            epochs_no_improve += 1

        # ✅ early stop
        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"[EARLY STOP] No {args.monitor} improvement for {epochs_no_improve} epochs "
                f"(best={best:.4f} at epoch {best_epoch})."
            )
            break

    print("=" * 90)
    print(f"[DONE] Severity-only training finished. Best checkpoint: {args.save} (best {args.monitor}={best:.4f} at epoch {best_epoch})")


if __name__ == "__main__":
    main()