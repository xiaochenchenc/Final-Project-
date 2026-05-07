import os
import json
import csv
import subprocess
from datetime import datetime


BASE = r"c:\Users\86139\Desktop\Train_MTL"
DATA_DIR = os.path.join(BASE, "Data", "processed_ablation_small")
RESULT_DIR = os.path.join(BASE, "results", "ablation_quick")
CKPT_DIR = os.path.join(BASE, "checkpoints", "ablation_quick")
HF_DIR = os.path.join(BASE, "checkpoints_bert_ablation_quick")

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(HF_DIR, exist_ok=True)


def run_cmd(name: str, cmd: list[str]) -> tuple[bool, str]:
    log_path = os.path.join(RESULT_DIR, f"{name}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"[START] {datetime.now().isoformat()}\n")
        f.write("[CMD] " + " ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=BASE, stdout=f, stderr=subprocess.STDOUT)
        ok = p.returncode == 0
        f.write(f"\n[END] {datetime.now().isoformat()} | returncode={p.returncode}\n")
    return ok, log_path


def read_raw_pt_metrics(pt_path: str) -> dict:
    import torch

    if not os.path.exists(pt_path):
        return {}
    ck = torch.load(pt_path, map_location="cpu")
    m = ck.get("metrics", {}) or {}
    out = {}
    for k in ["acc", "f1", "precision", "recall", "top3_acc", "top5_acc"]:
        if k in m:
            out[k] = m[k]
    return out


def read_bert_ablation_val_metrics(out_dir: str, monitor: str = "f1_macro") -> dict:
    """优先读 train_bert_ablation 写出的 ablation_val_metrics.json，避免多实验共用目录时误读。"""
    jpath = os.path.join(out_dir, "ablation_val_metrics.json")
    if not os.path.isfile(jpath):
        return {}
    with open(jpath, "r", encoding="utf-8") as f:
        blob = json.load(f)
    fe = blob.get("final_eval") or {}
    key = f"eval_{monitor}"
    out = {
        "eval_acc": fe.get("eval_acc"),
        "eval_f1_weighted": fe.get("eval_f1_weighted"),
        "eval_f1_macro": fe.get("eval_f1_macro"),
        "eval_top2_acc": fe.get("eval_top2_acc"),
        "eval_top3_acc": fe.get("eval_top3_acc"),
        "eval_top5_acc": fe.get("eval_top5_acc"),
        "monitor": monitor,
        "best_monitor": fe.get(key),
        "best_metric_trainer_state": blob.get("best_metric"),
        "best_model_checkpoint": blob.get("best_model_checkpoint"),
    }
    return out


def read_hf_best_metrics(out_dir: str, monitor: str = "f1_macro") -> dict:
    # parse trainer_state in latest checkpoint directories
    if not os.path.isdir(out_dir):
        return {}
    cands = []
    for n in os.listdir(out_dir):
        if n.startswith("checkpoint-"):
            p = os.path.join(out_dir, n, "trainer_state.json")
            if os.path.exists(p):
                cands.append(p)
    if not cands:
        return {}

    def _ckpt_step(path: str) -> int:
        base = os.path.basename(os.path.dirname(path))
        try:
            return int(base.split("-", 1)[1])
        except (IndexError, ValueError):
            return -1

    cands.sort(key=_ckpt_step)
    # use latest trainer_state by training step (not lexicographic string sort)
    st = json.load(open(cands[-1], "r", encoding="utf-8"))
    best = None
    best_val = None
    key = f"eval_{monitor}"
    for row in st.get("log_history", []):
        if key in row:
            v = row.get(key)
            if isinstance(v, (int, float)) and (best is None or v > best_val):
                best = row
                best_val = v
    if best is None:
        return {}
    return {
        "eval_acc": best.get("eval_acc"),
        "eval_f1_weighted": best.get("eval_f1_weighted"),
        "eval_f1_macro": best.get("eval_f1_macro"),
        "eval_top2_acc": best.get("eval_top2_acc"),
        "eval_top3_acc": best.get("eval_top3_acc"),
        "eval_top5_acc": best.get("eval_top5_acc"),
        "monitor": monitor,
        "best_monitor": best_val,
    }


def main():
    exps = []

    # raw cause
    raw_cause_base = [
        "python",
        "train_raw_cause.py",
        "--data_dir",
        DATA_DIR,
        "--epochs",
        "6",
        "--early_stop_patience",
        "2",
        "--batch_size",
        "256",
        "--lr",
        "5e-4",
        "--save",
    ]
    raw_cause_cfgs = [
        ("raw_cause_baseline", []),
        ("raw_cause_no_pos", ["--abl_model", "--abl_no_pos"]),
        ("raw_cause_no_tfm", ["--abl_model", "--abl_transformer_layers", "0"]),
        ("raw_cause_cls_ln", ["--abl_model", "--abl_pooling", "cls", "--abl_pre_head_ln"]),
        # 与 tfm_cnn / tfm_bigru 同 ablation 分支；仅 addon=none（默认），纯 Transformer 对照
        ("raw_cause_tfm_baseline", ["--abl_model"]),
        ("raw_cause_tfm_cnn", ["--abl_model", "--abl_addon", "cnn"]),
        ("raw_cause_tfm_bigru", ["--abl_model", "--abl_addon", "bigru"]),
        ("raw_cause_tfm_cbam", ["--abl_model", "--abl_addon", "cbam"]),
    ]
    for name, extra in raw_cause_cfgs:
        pt = os.path.join(CKPT_DIR, f"{name}.pt")
        cmd = raw_cause_base + [pt] + extra
        exps.append(("raw_cause", name, cmd, pt, None))

    # raw severity
    raw_sev_base = [
        "python",
        "train_raw_severity.py",
        "--data_dir",
        DATA_DIR,
        "--epochs",
        "6",
        "--early_stop_patience",
        "2",
        "--batch_size",
        "256",
        "--lr",
        "5e-4",
        "--save",
    ]
    raw_sev_cfgs = [
        ("raw_severity_baseline", []),
        ("raw_severity_no_pos", ["--abl_model", "--abl_no_pos"]),
        ("raw_severity_no_tfm", ["--abl_model", "--abl_transformer_layers", "0"]),
        ("raw_severity_cls_ln", ["--abl_model", "--abl_pooling", "cls", "--abl_pre_head_ln"]),
        ("raw_severity_tfm_baseline", ["--abl_model"]),
        ("raw_severity_tfm_cnn", ["--abl_model", "--abl_addon", "cnn"]),
        ("raw_severity_tfm_bigru", ["--abl_model", "--abl_addon", "bigru"]),
        ("raw_severity_tfm_cbam", ["--abl_model", "--abl_addon", "cbam"]),
    ]
    for name, extra in raw_sev_cfgs:
        pt = os.path.join(CKPT_DIR, f"{name}.pt")
        cmd = raw_sev_base + [pt] + extra
        exps.append(("raw_severity", name, cmd, pt, None))

    # bert cause/severity
    bert_base = [
        "python",
        "train_bert_ablation.py",
        "--data_dir",
        DATA_DIR,
        "--epochs",
        "2",
        "--early_stop_patience",
        "2",
        "--batch_size",
        "64",
        "--fp16",
        "--monitor",
        "f1_macro",
        "--no_task_subdir",
    ]
    bert_cfgs = [
        ("baseline", []),
        ("no_encoder", ["--bert_no_encoder"]),
        ("cls_pool", ["--bert_pooling", "cls"]),
        ("linear_head", ["--bert_classifier", "linear"]),
    ]
    for task in ["cause", "severity"]:
        for suffix, extra in bert_cfgs:
            name = f"bert_{task}_{suffix}"
            exp_out = os.path.join(HF_DIR, name)
            cmd = bert_base + ["--task", task, "--out_dir", exp_out] + extra
            exps.append((f"bert_{task}", name, cmd, None, exp_out))

    summary_rows = []
    for group, name, cmd, pt_path, hf_out in exps:
        ok, log_path = run_cmd(name, cmd)
        row = {
            "group": group,
            "exp": name,
            "ok": int(ok),
            "log_path": log_path,
        }
        if pt_path:
            row.update(read_raw_pt_metrics(pt_path))
            row["checkpoint"] = pt_path
        if hf_out:
            m = read_bert_ablation_val_metrics(hf_out, monitor="f1_macro")
            if not m or m.get("eval_f1_macro") is None:
                m = read_hf_best_metrics(hf_out, monitor="f1_macro")
            row.update(m)
            row["checkpoint_dir"] = hf_out
        summary_rows.append(row)

        # update partial summary after each run
        sum_path = os.path.join(RESULT_DIR, "ablation_summary_quick.csv")
        keys = sorted({k for r in summary_rows for k in r.keys()})
        with open(sum_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)

    print("[DONE] quick ablation suite finished")
    print("summary:", os.path.join(RESULT_DIR, "ablation_summary_quick.csv"))


if __name__ == "__main__":
    main()

