# Data_Process/prepare_data_raw_group50.py
# 从 Data/data_raw.csv 生成 “group50 致因” 版本的可训练数据：
# - cause_id 使用 make_cause_groups_50.py 生成的 group50_id（约 50 类）
# - 输出到 Data/processed_group50/{train,val,test}.csv 和 metadata.json
#
# 用法（先确保已运行 make_cause_groups_50.py 生成 mapping）：
#   python make_cause_groups_50.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data
#   python Data_Process/prepare_data_raw_group50.py
#
# 训练时：
#   python train_raw_cause.py --data_dir Data/processed_group50 --epochs 30 ...

import csv
import json
import os
from collections import Counter

import numpy as np


RAW_PATH = "Data/data_raw.csv"
OUT_DIR = "Data/processed_group50"
GROUP50_JSON = "Data/cause_group50_mapping.json"  # 由 make_cause_groups_50.py 生成：raw_code -> group50_id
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
    "Persons Evacuated",
    "Railroad Employees Killed",
    "Railroad Employees Injured",
    "Passengers Killed",
    "Passengers Injured",
    "Others Killed",
    "Others Injured",
    "Total Persons Killed",
    "Total Persons Injured",
    "Latitude",
    "Longitude",
    "Track Density",
]

# 类别特征列（字符串，将映射为整数）
CATEGORICAL_COLS = [
    "Accident Type Code",
    "Visibility",
    "Weather Condition",
    "Track Type",
    "Track Class",
    "Equipment Type",
    "Equipment Attended",
]

# 标签列（原始 FRA 致因码，字符串）
CAUSE_COL = "Primary Accident Cause Code"

# 严重度由下面三列推导
SEVERITY_COLS = ["Total Persons Killed", "Total Persons Injured", "Total Damage Cost"]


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


def load_group50_mapping(json_path: str):
    """
    读取 make_cause_groups_50.py 生成的 JSON：
      { "raw_code": group50_id, ... }
    返回 {raw_code(str): group50_id(int)}。
    """
    if not os.path.exists(json_path):
        raise SystemExit(f"[ERROR] group50 mapping json not found: {json_path}. "
                         f"请先运行 make_cause_groups_50.py 生成。")
    with open(json_path, encoding="utf-8") as f:
        obj = json.load(f)
    mapping = {}
    for k, v in obj.items():
        code = str(k).strip()
        if not code:
            continue
        try:
            gid = int(v)
        except Exception:
            continue
        mapping[code] = gid
    if not mapping:
        raise SystemExit(f"[ERROR] empty mapping loaded from {json_path}")
    print(f"[INFO] Loaded group50 mapping: {len(mapping)} raw codes")
    return mapping


def row_to_numeric_group50(row, cause_col, group50_map, cat_encoders, numeric_cols, categorical_cols):
    """返回 (feature_vec, group50_id, severity_id)，无效样本返回 None"""
    cause_raw = row.get(cause_col) or ""
    cause_raw = str(cause_raw).strip()
    if not cause_raw:
        return None
    gid = group50_map.get(cause_raw)
    if gid is None:
        # 原始 code 不在映射里则丢弃
        return None
    severity_id = severity_from_row(row)

    feats = []
    for col in numeric_cols:
        feats.append(parse_number(row.get(col, 0)))
    for col in categorical_cols:
        v = str(row.get(col) or "").strip() or "__empty__"
        feats.append(cat_encoders[col].get(v, 0))
    return (feats, gid, severity_id)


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

    # 读取 group50 映射（raw_code -> group50_id）
    print(f"Loading group50 mapping from {GROUP50_JSON}")
    group50_map = load_group50_mapping(GROUP50_JSON)

    # 类别编码器
    cat_encoders = build_cat_encoders(rows, categorical_cols)

    # 转成 (features, group50_id, severity_id)
    data = []
    group_counter = Counter()
    for row in rows:
        t = row_to_numeric_group50(row, cause_col, group50_map, cat_encoders, numeric_cols, categorical_cols)
        if t is not None:
            feats, gid, sid = t
            data.append((feats, gid, sid))
            group_counter[gid] += 1

    if not data:
        raise SystemExit("[ERROR] no valid samples after applying group50 mapping")

    num_causes = len(group_counter)
    print(f"Unique group50 causes (in data): {num_causes}")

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

    # metadata：保持结构与原 processed 一致，方便下游使用
    metadata = {
        "num_causes": num_causes,
        "num_severity": 3,
        "cause_min_count": None,
        "num_features": num_features,
        "numeric_dim": len(numeric_cols),
        "categorical_dim": len(categorical_cols),
        "feature_names": numeric_cols + categorical_cols,
        # 这里没有单独的名字，用 id 自己映射自己，主要是为了 evaluate/predict 兼容
        "cause2id": {str(i): i for i in sorted(group_counter.keys())},
        "cat_encoders": {k: list(v.keys()) for k, v in cat_encoders.items()},
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Wrote {meta_path}")

    # 简单展示一下每个 group50 的样本数（前 20 个）
    print("group50_id counts (top 20):")
    for gid, cnt in group_counter.most_common(20):
        print(f"  {gid}: {cnt}")

    print("Done.")


if __name__ == "__main__":
    main()

