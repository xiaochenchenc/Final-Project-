# Data_Process/prepare_data_raw.py
# 从 Data/data_raw.csv 生成可训练数据：事故致因分类 + 严重度预测
# 输出：Data/processed/train.csv, val.csv, test.csv 及 metadata（8:1:1 三划分）

import csv
import json
import re
import os
from collections import Counter

import numpy as np
import pandas as pd

RAW_PATH = "Data/data_raw.csv"
OUT_DIR = "Data/processed"
CAUSE_CODE_XLS = "Data/Train_Accident_Cause_Codes.xls"  # 原始致因码 → Title/Category 对照表
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
RANDOM_SEED = 42

# 数值特征列（空/非法填 0）
NUMERIC_COLS = [
    "Milepost",
    "Temperature",
    "Train Speed",
    "Maximum Speed",
    "Gross Tonnage",
    "Equipment Damage Cost",
    "Track Damage Cost",
    "Total Damage Cost",
    "Hazmat Cars",
    "Hazmat Cars Damaged",
    "Hazmat Released Cars",
    "Persons Evacuated",
    "Railroad Employees Killed",
    "Railroad Employees Injured",
    "Passengers Killed",
    "Passengers Injured",
    "Others Killed",
    "Others Injured",
    "Total Persons Killed",
    "Total Persons Injured",
    "Reporting Railroad Fatalities for 55a",
    "Reporting Railroad Injuries for 55a",
    "Total Killed Form 54",
    "Total Injured Form 54",
    "Engineers On Duty",
    "Firemen On Duty",
    "Conductors On Duty",
    "Brakemen On Duty",
    "Hours Engineers On Duty",
    "Minutes Engineers On Duty",
    "Hours Conductors On Duty",
    "Minutes Conductors On Duty",
    "Latitude",
    "Longitude",
    "Track Density",
]
# 类别特征列（字符串，将映射为整数）
CATEGORICAL_COLS = [
    "Accident Type Code",
    "Accident Type",
    "Visibility",
    "Weather Condition",
    "Track Type",
    "Track Class",
    "Equipment Type",
    "Equipment Attended",
]
# 标签列（原始 FRA 致因码）
CAUSE_COL = "Primary Accident Cause Code"
# 严重度由下面三列推导
SEVERITY_COLS = ["Total Persons Killed", "Total Persons Injured", "Total Damage Cost"]
# 致因合并：样本数少于此阈值的类别合并为 OTHER，减少长尾、提升致因预测
CAUSE_MIN_COUNT = 50


def load_cause_mapping(xls_path: str) -> dict:
    """
    从 Train_Accident_Cause_Codes.xls 读取致因对照表：
    Code, Description, Category, Title

    这里**将 Category 作为最终致因标签**（大约 30 类），保证致因分类是“有逻辑的 30 类左右”。
    （如果某些行 Category 为空，则退回 Title 或 Description）
    """
    df = pd.read_excel(xls_path)
    mapping = {}
    for _, row in df.iterrows():
        code = str(row.get("Code", "")).strip()
        if not code:
            continue
        # 优先用 Category（30 类左右）
        cat = str(row.get("Category", "")).strip()
        cat = " ".join(cat.split())  # 规整多余空格，例如 "  Body " -> "Body"
        title = str(row.get("Title", "")).strip()
        desc = str(row.get("Description", "")).strip()

        if cat:
            label = cat
        elif title:
            label = title
        elif desc:
            label = desc
        else:
            label = code  # 实在没有就退回原始 code

        mapping[code] = label
    return mapping


def parse_number(s):
    if s is None or str(s).strip() == "":
        return 0.0
    s = str(s).strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return 0.0


def load_rows(path):
    rows = []
    # 若 utf-8 失败则尝试 gbk（常见于 Windows 导出的 CSV）
    try:
        with open(path, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            for row in reader:
                rows.append(row)
        return rows, fieldnames
    except UnicodeDecodeError:
        pass
    with open(path, encoding="gbk", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            rows.append(row)
    return rows, fieldnames


def filter_cols(cols, available):
    """只保留 CSV 里存在的列"""
    return [c for c in cols if c in available]


def build_cause_map(rows, cause_col, cause_mapping, min_count=0):
    """
    构建 归纳后的致因 -> id 映射。
    - 先用 cause_mapping 将原始 Code 映射为 \"Title + Category\" 形式
    - min_count>0 时，样本数<min_count 的类别合并为 __OTHER__
    """
    counter = Counter()
    for row in rows:
        c = row.get(cause_col) or ""
        c = str(c).strip()
        if not c:
            continue
        label = cause_mapping.get(c)
        if not label:
            continue
        counter[label] += 1
    if min_count <= 0:
        cause_list = sorted(counter.keys())
        cause2id = {c: i for i, c in enumerate(cause_list)}
        return cause2id, len(cause_list), counter
    # 只保留样本数 >= min_count 的类别，其余合并为 OTHER
    frequent = sorted([c for c, n in counter.items() if n >= min_count])
    cause2id = {c: i for i, c in enumerate(frequent)}
    cause2id["__OTHER__"] = len(frequent)
    return cause2id, len(cause2id), counter


def severity_from_row(row):
    """根据死亡、受伤、损失金额划分为 0/1/2（低/中/高）"""
    killed = int(parse_number(row.get("Total Persons Killed", 0)))
    injured = int(parse_number(row.get("Total Persons Injured", 0)))
    damage = parse_number(row.get("Total Damage Cost", 0))
    if killed >= 2 or injured >= 10 or damage >= 500_000:
        return 2
    if killed >= 1 or injured >= 3 or damage >= 50_000:
        return 1
    return 0


def build_cat_encoders(rows, categorical_cols):
    encoders = {}
    for col in categorical_cols:
        vals = []
        for row in rows:
            v = row.get(col) or ""
            vals.append(str(v).strip() or "__empty__")
        unique = sorted(set(vals))
        encoders[col] = {u: i for i, u in enumerate(unique)}
    return encoders


def row_to_numeric(row, cause_col, cause_mapping, cause2id, cat_encoders, numeric_cols, categorical_cols):
    """返回 (feature_vec, cause_id, severity_id)，无效样本返回 None"""
    cause_raw = row.get(cause_col) or ""
    cause_raw = str(cause_raw).strip()
    if not cause_raw:
        return None
    # 将原始 Code 映射为 \"Title + Category\" 致因标签
    label = cause_mapping.get(cause_raw)
    if not label:
        # 找不到映射时，尝试并入 OTHER
        cause_id = cause2id.get("__OTHER__", -1)
    else:
        cause_id = cause2id.get(label, cause2id.get("__OTHER__", -1))
    if cause_id < 0:
        return None
    severity_id = severity_from_row(row)
    feats = []
    for col in numeric_cols:
        feats.append(parse_number(row.get(col, 0)))
    for col in categorical_cols:
        v = str(row.get(col) or "").strip() or "__empty__"
        feats.append(cat_encoders[col].get(v, 0))
    return (feats, cause_id, severity_id)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print("Loading", RAW_PATH)
    rows, fieldnames = load_rows(RAW_PATH)
    print(f"Total rows: {len(rows)}")
    available = set(fieldnames)
    numeric_cols = filter_cols(NUMERIC_COLS, available)
    categorical_cols = filter_cols(CATEGORICAL_COLS, available)
    cause_col = CAUSE_COL if CAUSE_COL in available else "Accident Cause Code"
    if cause_col not in available:
        raise SystemExit("CSV 中缺少原因列 Primary Accident Cause Code / Accident Cause Code")
    print("Numeric cols:", len(numeric_cols), "Categorical cols:", len(categorical_cols))

    # 加载致因对照表（Code -> \"Title + Category\"）
    print(f"Loading cause mapping from {CAUSE_CODE_XLS}")
    cause_mapping = load_cause_mapping(CAUSE_CODE_XLS)
    print(f"Total mapping entries: {len(cause_mapping)}")

    cause2id, num_causes, cause_counter = build_cause_map(rows, cause_col, cause_mapping, min_count=CAUSE_MIN_COUNT)
    n_merged = sum(1 for c, n in cause_counter.items() if n < CAUSE_MIN_COUNT)
    print(f"Unique causes (after merge): {num_causes} (merged {n_merged} rare classes with <{CAUSE_MIN_COUNT} samples)")

    cat_encoders = build_cat_encoders(rows, categorical_cols)

    data = []
    for row in rows:
        t = row_to_numeric(row, cause_col, cause_mapping, cause2id, cat_encoders, numeric_cols, categorical_cols)
        if t is not None:
            data.append(t)

    print(f"Valid samples: {len(data)}")
    indices = np.random.permutation(len(data))
    n = len(data)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    num_features = len(numeric_cols) + len(categorical_cols)

    def write_split(name, idx_list):
        path = os.path.join(OUT_DIR, f"{name}.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write("cause_id,severity_id," + ",".join([f"f{i}" for i in range(num_features)]) + "\n")
            for i in idx_list:
                feats, cid, sid = data[i]
                line = f"{cid},{sid}," + ",".join(map(str, feats)) + "\n"
                f.write(line)
        print(f"Wrote {path} ({len(idx_list)} samples)")

    write_split("train", train_idx)
    write_split("val", val_idx)
    write_split("test", test_idx)

    # 数值列归一化：用训练集统计 mean/std
    train_feats = np.array([data[i][0] for i in train_idx], dtype=np.float64)
    mean = train_feats.mean(axis=0)
    std = train_feats.std(axis=0)
    std[std < 1e-6] = 1.0

    metadata = {
        "num_causes": num_causes,
        "num_severity": 3,
        "cause_min_count": CAUSE_MIN_COUNT,
        "num_features": num_features,
        "numeric_dim": len(numeric_cols),
        "categorical_dim": len(categorical_cols),
        "feature_names": numeric_cols + categorical_cols,
        "cause2id": cause2id,
        "cat_encoders": {k: list(v.keys()) for k, v in cat_encoders.items()},
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Wrote {meta_path}")

    print("Done.")


if __name__ == "__main__":
    main()
