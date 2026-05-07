# # Data_Process/prepare_data_raw_group5.py
# # 从 Data/data_raw.csv 生成 “5 大类致因” 版本的可训练数据：
# # - cause_id 使用 make_cause_groups_5.py 生成的 group5_id（按 Cause Code 首字母 H/T/E/S/M）
# # - 输出到 Data/processed_group5/{train,val,test}.csv 和 metadata.json
# #
# # 用法（先确保已运行 make_cause_groups_5.py 生成 mapping）：
# #   python make_cause_groups_5.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data
# #   python Data_Process/prepare_data_raw_group5.py
# #
# # 训练时：
# #   python train_raw_cause.py --data_dir Data/processed_group5 --epochs 30 ...

# import csv
# import json
# import os
# from collections import Counter

# import numpy as np


# RAW_PATH = "Data/data_raw.csv"
# OUT_DIR = "Data/processed_group5"
# GROUP5_JSON = "Data/cause_group5_mapping.json"  # 由 make_cause_groups_5.py 生成：raw_code -> group5_id
# TRAIN_RATIO = 0.8
# VAL_RATIO = 0.1
# RANDOM_SEED = 42

# # 数值特征列（空/非法填 0）
# # 按你的要求，仅保留与速度/载重/Hazmat/温度强相关的列
# NUMERIC_COLS = [
#     "Temperature",
#     "Train Speed",
#     "Maximum Speed",
#     "Gross Tonnage",
#     "Hazmat Cars",
#     "Hazmat Cars Damaged",
#     "Hazmat Released Cars",
# ]

# # 类别特征列（字符串，将映射为整数）
# # 按你的要求，仅保留事故类型与环境相关列
# CATEGORICAL_COLS = [
#     "Accident Type Code",
#     "Visibility",
#     "Weather Condition",
# ]

# # 标签列（原始 FRA 致因码，字符串）
# CAUSE_COL = "Primary Accident Cause Code"

# # 严重度由下面三列推导
# SEVERITY_COLS = ["Total Persons Killed", "Total Persons Injured", "Total Damage Cost"]


# def parse_number(s):
#     if s is None or str(s).strip() == "":
#         return 0.0
#     s = str(s).strip().replace(",", "")
#     try:
#         return float(s)
#     except ValueError:
#         return 0.0


# def load_rows(path):
#     rows = []
#     # 若 utf-8 失败则尝试 gbk（常见于 Windows 导出的 CSV）
#     try:
#         with open(path, encoding="utf-8-sig") as f:
#             reader = csv.DictReader(f)
#             fieldnames = list(reader.fieldnames or [])
#             for row in reader:
#                 rows.append(row)
#         return rows, fieldnames
#     except UnicodeDecodeError:
#         pass
#     with open(path, encoding="gbk", errors="replace") as f:
#         reader = csv.DictReader(f)
#         fieldnames = list(reader.fieldnames or [])
#         for row in reader:
#             rows.append(row)
#     return rows, fieldnames


# def filter_cols(cols, available):
#     """只保留 CSV 里存在的列"""
#     return [c for c in cols if c in available]


# def severity_from_row(row):
#     """根据死亡、受伤、损失金额划分为 0/1/2（低/中/高）"""
#     killed = int(parse_number(row.get("Total Persons Killed", 0)))
#     injured = int(parse_number(row.get("Total Persons Injured", 0)))
#     damage = parse_number(row.get("Total Damage Cost", 0))
#     if killed >= 2 or injured >= 10 or damage >= 500_000:
#         return 2
#     if killed >= 1 or injured >= 3 or damage >= 50_000:
#         return 1
#     return 0


# def build_cat_encoders(rows, categorical_cols):
#     encoders = {}
#     for col in categorical_cols:
#         vals = []
#         for row in rows:
#             v = row.get(col) or ""
#             vals.append(str(v).strip() or "__empty__")
#         unique = sorted(set(vals))
#         encoders[col] = {u: i for i, u in enumerate(unique)}
#     return encoders


# def load_group5_mapping(json_path: str):
#     """
#     读取 make_cause_groups_5.py 生成的 JSON：
#       { "raw_code": group5_id, ... }
#     返回 {raw_code(str): group5_id(int)}。
#     """
#     if not os.path.exists(json_path):
#         raise SystemExit(
#             f"[ERROR] group5 mapping json not found: {json_path}. "
#             f"请先运行 make_cause_groups_5.py 生成。"
#         )
#     with open(json_path, encoding="utf-8") as f:
#         obj = json.load(f)
#     mapping = {}
#     for k, v in obj.items():
#         code = str(k).strip().upper()
#         if not code:
#             continue
#         try:
#             gid = int(v)
#         except Exception:
#             continue
#         mapping[code] = gid
#     if not mapping:
#         raise SystemExit(f"[ERROR] empty mapping loaded from {json_path}")
#     print(f"[INFO] Loaded group5 mapping: {len(mapping)} raw codes")
#     return mapping


# def row_to_numeric_group5(row, cause_col, group5_map, cat_encoders, numeric_cols, categorical_cols):
#     """返回 (feature_vec, group5_id, severity_id)，无效样本返回 None。"""
#     cause_raw = row.get(cause_col) or ""
#     cause_raw = str(cause_raw).strip().upper()
#     if not cause_raw:
#         return None
#     gid = group5_map.get(cause_raw)
#     if gid is None:
#         return None
#     severity_id = severity_from_row(row)

#     feats = []
#     for col in numeric_cols:
#         feats.append(parse_number(row.get(col, 0)))
#     for col in categorical_cols:
#         v = str(row.get(col) or "").strip() or "__empty__"
#         feats.append(cat_encoders[col].get(v, 0))

#     return (feats, gid, severity_id)


# def main():
#     os.makedirs(OUT_DIR, exist_ok=True)
#     np.random.seed(RANDOM_SEED)

#     print("Loading", RAW_PATH)
#     rows, fieldnames = load_rows(RAW_PATH)
#     print(f"Total rows: {len(rows)}")
#     available = set(fieldnames)
#     numeric_cols = filter_cols(NUMERIC_COLS, available)
#     categorical_cols = filter_cols(CATEGORICAL_COLS, available)

#     cause_col = CAUSE_COL if CAUSE_COL in available else "Accident Cause Code"
#     if cause_col not in available:
#         raise SystemExit("CSV 中缺少原因列 Primary Accident Cause Code / Accident Cause Code")
#     print("Numeric cols:", len(numeric_cols), "Categorical cols:", len(categorical_cols))

#     # 读取 group5 映射（raw_code -> group5_id）
#     print(f"Loading group5 mapping from {GROUP5_JSON}")
#     group5_map = load_group5_mapping(GROUP5_JSON)

#     # 类别编码器
#     cat_encoders = build_cat_encoders(rows, categorical_cols)

#     # 转成 (features, group5_id, severity_id)
#     data = []
#     group_counter = Counter()
#     for row in rows:
#         t = row_to_numeric_group5(row, cause_col, group5_map, cat_encoders, numeric_cols, categorical_cols)
#         if t is not None:
#             feats, gid, sid = t
#             data.append((feats, gid, sid))
#             group_counter[gid] += 1

#     if not data:
#         raise SystemExit("[ERROR] no valid samples after applying group5 mapping")

#     num_causes = len(group_counter)
#     print(f"Unique group5 causes (in data): {num_causes}")

#     print(f"Valid samples: {len(data)}")
#     indices = np.random.permutation(len(data))
#     n = len(data)
#     n_train = int(n * TRAIN_RATIO)
#     n_val = int(n * VAL_RATIO)
#     n_test = n - n_train - n_val

#     train_idx = indices[:n_train]
#     val_idx = indices[n_train : n_train + n_val]
#     test_idx = indices[n_train + n_val :]

#     num_features = len(numeric_cols) + len(categorical_cols)

#     def write_split(name, idx_list):
#         path = os.path.join(OUT_DIR, f"{name}.csv")
#         with open(path, "w", encoding="utf-8-sig", newline="") as f:
#             f.write("cause_id,severity_id," + ",".join([f"f{i}" for i in range(num_features)]) + "\n")
#             for i in idx_list:
#                 feats, cid, sid = data[i]
#                 line = f"{cid},{sid}," + ",".join(map(str, feats)) + "\n"
#                 f.write(line)
#         print(f"Wrote {path} ({len(idx_list)} samples)")

#     write_split("train", train_idx)
#     write_split("val", val_idx)
#     write_split("test", test_idx)

#     # 数值列归一化：用训练集统计 mean/std
#     train_feats = np.array([data[i][0] for i in train_idx], dtype=np.float64)
#     mean = train_feats.mean(axis=0)
#     std = train_feats.std(axis=0)
#     std[std < 1e-6] = 1.0

#     # metadata：保持结构与原 processed 一致，方便下游使用
#     metadata = {
#         "num_causes": num_causes,
#         "num_severity": 3,
#         "cause_min_count": None,
#         "num_features": num_features,
#         "numeric_dim": len(numeric_cols),
#         "categorical_dim": len(categorical_cols),
#         "feature_names": numeric_cols + categorical_cols,
#         # 这里没有单独的名字，用 id 自己映射自己，主要是为了 evaluate/predict 兼容
#         "cause2id": {str(i): i for i in sorted(group_counter.keys())},
#         "cat_encoders": {k: list(v.keys()) for k, v in cat_encoders.items()},
#         "mean": mean.tolist(),
#         "std": std.tolist(),
#     }
#     meta_path = os.path.join(OUT_DIR, "metadata.json")
#     with open(meta_path, "w", encoding="utf-8") as f:
#         json.dump(metadata, f, ensure_ascii=False, indent=2)
#     print(f"Wrote {meta_path}")

#     # 简单展示一下每个 group5 的样本数
#     print("group5_id counts:")
#     for gid, cnt in sorted(group_counter.items()):
#         print(f"  {gid}: {cnt}")

#     print("Done.")


# if __name__ == "__main__":
#     main()



# Data_Process/prepare_data_raw_group5.py
# “尽可能提升”的 group5 致因分类数据集预处理（稳定版：不用sklearn聚类，改用经纬度网格binning）
# - 结构化特征 + 特征工程：时间/地理bin/费用log与比例/疲劳(on-duty)/缺失指示/环境/速度/轨道/设备等
# - 标签：优先 Primary Accident Cause Code；否则回退 Accident Cause Code
# - 输出：Data/processed_group5/{train,val,test}.csv + metadata.json
# - 不会把标签列作为输入特征，避免泄漏

import csv
import json
import os
import re
from collections import Counter
from datetime import datetime

import numpy as np

RAW_PATH = "Data/data_raw.csv"
OUT_DIR = "Data/processed_group5"
GROUP5_JSON = "Data/cause_group5_mapping.json"  # raw_code -> group5_id (H/T/E/S/M)

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
RANDOM_SEED = 42

# ========= 地理特征：网格化（稳定，不用sklearn）=========
ENABLE_GEO_BINNING = True
GEO_BIN_DEG = 0.5  # 网格大小：0.25/0.5/1.0 都可以；越小越细

# 时间解析：尽可能覆盖 Date/Time
DATE_FORMATS = ["%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"]
TIME_FORMATS = ["%I:%M %p", "%I:%M:%S %p", "%H:%M", "%H:%M:%S"]

# ========= 基础列清单（存在则用，不存在自动跳过）=========
NUMERIC_BASE_COLS = [
    "Train Speed",
    "Maximum Speed",
    "Temperature",
    "Milepost",
    "Gross Tonnage",
    "Track Density",
    "Hazmat Cars",
    "Hazmat Cars Damaged",
    "Hazmat Released Cars",
    "Persons Evacuated",
    "Engineers On Duty",
    "Firemen On Duty",
    "Conductors On Duty",
    "Brakemen On Duty",
    "Hours Engineers On Duty",
    "Minutes Engineers On Duty",
    "Hours Conductors On Duty",
    "Minutes Conductors On Duty",
    "Railroad Employees Killed",
    "Railroad Employees Injured",
    "Passengers Killed",
    "Passengers Injured",
    "Others Killed",
    "Others Injured",
    "Total Persons Killed",
    "Total Persons Injured",
    "Equipment Damage Cost",
    "Track Damage Cost",
    "Total Damage Cost",
    "Latitude",
    "Longitude",
    "Accident Type Code",
]

CATEGORICAL_BASE_COLS = [
    "Accident Type",
    "Visibility",
    "Weather Condition",
    "Track Type",
    "Track Class",
    "Equipment Type",
    "Equipment Attended",
]

CAUSE_COL_PRIMARY = "Primary Accident Cause Code"
CAUSE_COL_FALLBACK = "Accident Cause Code"


def parse_number(v):
    if v is None:
        return 0.0
    s = str(v).strip()
    if s == "":
        return 0.0
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_milepost(v):
    if v is None:
        return 0.0
    s = str(v).strip()
    if s == "":
        return 0.0
    s2 = s.replace(",", "")
    try:
        return float(s2)
    except ValueError:
        m = re.search(r"(\d+(\.\d+)?)", s2)
        if not m:
            return 0.0
        try:
            return float(m.group(1))
        except Exception:
            return 0.0


def is_missing(v):
    if v is None:
        return 1.0
    s = str(v).strip()
    return 1.0 if s == "" else 0.0


def safe_str(v):
    s = "" if v is None else str(v).strip()
    return s if s != "" else "__empty__"


def parse_date_time(date_str, time_str):
    ds = safe_str(date_str)
    ts = safe_str(time_str)
    if ds == "__empty__":
        return (0, 0, 0, 0, 0, 0, 0, 0, 0)

    d = None
    for fmt in DATE_FORMATS:
        try:
            d = datetime.strptime(ds, fmt)
            break
        except Exception:
            pass

    hour, minute = 0, 0
    if ts != "__empty__":
        ok = False
        for tfmt in TIME_FORMATS:
            try:
                t = datetime.strptime(ts, tfmt)
                hour, minute = t.hour, t.minute
                ok = True
                break
            except Exception:
                pass
        if not ok:
            m = re.search(r"(\d{1,2}):(\d{2})", ts)
            if m:
                try:
                    hour, minute = int(m.group(1)), int(m.group(2))
                except Exception:
                    hour, minute = 0, 0

    if d is None:
        return (0, 0, 0, 0, hour, minute, 0, 0, 0)

    year, month, day = d.year, d.month, d.day
    dow = d.weekday()
    is_weekend = 1 if dow >= 5 else 0
    is_night = 1 if (hour >= 20 or hour < 6) else 0
    return (year, month, day, dow, hour, minute, is_night, is_weekend, 1)


def load_rows(path):
    rows = []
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


def load_group5_mapping(json_path: str):
    if not os.path.exists(json_path):
        raise SystemExit(
            f"[ERROR] group5 mapping json not found: {json_path}. "
            f"请先运行 make_cause_groups_5.py 生成。"
        )
    with open(json_path, encoding="utf-8") as f:
        obj = json.load(f)
    mapping = {}
    for k, v in obj.items():
        code = str(k).strip().upper()
        if not code:
            continue
        try:
            gid = int(v)
        except Exception:
            continue
        mapping[code] = gid
    if not mapping:
        raise SystemExit(f"[ERROR] empty mapping loaded from {json_path}")
    print(f"[INFO] Loaded group5 mapping: {len(mapping)} raw codes")
    return mapping


def severity_from_row(row):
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
            vals.append(safe_str(row.get(col)))
        unique = sorted(set(vals))
        encoders[col] = {u: i for i, u in enumerate(unique)}
    return encoders


def geo_bin_features(lat, lon, bin_deg):
    """
    把经纬度变成三个“类别”：
    - geo_lat_bin: 整数bin
    - geo_lon_bin: 整数bin
    - geo_cell_id: "latbin_lonbin"
    缺失则返回 "__missing__"
    """
    if lat == 0.0 and lon == 0.0:
        return "__missing__", "__missing__", "__missing__"
    lat_bin = int(np.floor((lat + 90.0) / bin_deg))
    lon_bin = int(np.floor((lon + 180.0) / bin_deg))
    return str(lat_bin), str(lon_bin), f"{lat_bin}_{lon_bin}"


def row_to_features_and_labels(row, cause_col, group5_map, cat_encoders, cat_cols_plus):
    raw_code = safe_str(row.get(cause_col)).upper()
    if raw_code == "__empty__":
        return None
    gid = group5_map.get(raw_code)
    if gid is None:
        return None

    sid = severity_from_row(row)

    feats = []
    feat_names = []

    # -------- 数值基础列 + 缺失指示 --------
    for col in NUMERIC_BASE_COLS:
        if col not in row:
            continue

        if col == "Milepost":
            v = parse_milepost(row.get(col))
            feats.append(float(v)); feat_names.append("Milepost")
            feats.append(float(is_missing(row.get(col)))); feat_names.append("Milepost__is_missing")
            s = safe_str(row.get(col)).upper()
            feats.append(1.0 if "YARD" in s else 0.0); feat_names.append("Milepost__is_yard")
        elif col in ("Latitude", "Longitude"):
            v = parse_number(row.get(col))
            feats.append(float(v)); feat_names.append(col)
            feats.append(1.0 if v == 0.0 else 0.0); feat_names.append(f"{col}__is_missing")
        else:
            v = parse_number(row.get(col))
            feats.append(float(v)); feat_names.append(col)
            feats.append(float(is_missing(row.get(col)))); feat_names.append(f"{col}__is_missing")

    # -------- 时间特征 --------
    y, mo, d, dow, hh, mm, is_night, is_weekend, has_dt = parse_date_time(row.get("Date"), row.get("Time"))
    feats += [float(y), float(mo), float(d), float(dow), float(hh), float(mm), float(is_night), float(is_weekend), float(has_dt)]
    feat_names += ["dt_year", "dt_month", "dt_day", "dt_dow", "dt_hour", "dt_minute", "dt_is_night", "dt_is_weekend", "dt_has_dt"]

    # -------- on-duty 合成 --------
    eng_mins = 60.0 * parse_number(row.get("Hours Engineers On Duty")) + parse_number(row.get("Minutes Engineers On Duty"))
    con_mins = 60.0 * parse_number(row.get("Hours Conductors On Duty")) + parse_number(row.get("Minutes Conductors On Duty"))
    feats += [float(eng_mins), float(con_mins)]
    feat_names += ["engineer_on_duty_mins", "conductor_on_duty_mins"]
    feats += [
        1.0 if eng_mins >= 8 * 60 else 0.0,
        1.0 if eng_mins >= 10 * 60 else 0.0,
        1.0 if con_mins >= 8 * 60 else 0.0,
        1.0 if con_mins >= 10 * 60 else 0.0,
    ]
    feat_names += ["engineer_fatigue_8h", "engineer_fatigue_10h", "conductor_fatigue_8h", "conductor_fatigue_10h"]

    # -------- 费用 log + 比例 --------
    equip_cost = parse_number(row.get("Equipment Damage Cost"))
    track_cost = parse_number(row.get("Track Damage Cost"))
    total_cost = parse_number(row.get("Total Damage Cost"))
    feats += [np.log1p(equip_cost), np.log1p(track_cost), np.log1p(total_cost)]
    feat_names += ["log1p_equipment_cost", "log1p_track_cost", "log1p_total_cost"]
    denom = total_cost + 1.0
    feats += [equip_cost / denom, track_cost / denom]
    feat_names += ["equipment_cost_ratio", "track_cost_ratio"]

    # -------- 伤亡 log --------
    total_k = parse_number(row.get("Total Persons Killed"))
    total_i = parse_number(row.get("Total Persons Injured"))
    feats += [np.log1p(total_k), np.log1p(total_i)]
    feat_names += ["log1p_total_killed", "log1p_total_injured"]

    # -------- 速度关系 --------
    ts = parse_number(row.get("Train Speed"))
    ms = parse_number(row.get("Maximum Speed"))
    feats += [ts / (ms + 1.0), max(ms - ts, 0.0)]
    feat_names += ["speed_ratio_train_over_max", "speed_margin_max_minus_train"]

    # -------- Hazmat 比例 --------
    haz = parse_number(row.get("Hazmat Cars"))
    haz_d = parse_number(row.get("Hazmat Cars Damaged"))
    haz_r = parse_number(row.get("Hazmat Released Cars"))
    feats += [haz_d / (haz + 1.0), haz_r / (haz + 1.0)]
    feat_names += ["hazmat_damaged_ratio", "hazmat_released_ratio"]

    # -------- 地理 binning（类别特征：lat_bin/lon_bin/cell_id）--------
    if ENABLE_GEO_BINNING:
        lat = parse_number(row.get("Latitude"))
        lon = parse_number(row.get("Longitude"))
        lat_bin, lon_bin, cell_id = geo_bin_features(lat, lon, GEO_BIN_DEG)
        row["_geo_lat_bin"] = lat_bin
        row["_geo_lon_bin"] = lon_bin
        row["_geo_cell_id"] = cell_id
    else:
        row["_geo_lat_bin"] = "__disabled__"
        row["_geo_lon_bin"] = "__disabled__"
        row["_geo_cell_id"] = "__disabled__"

    # -------- 类别特征编码（包含 geo bins）--------
    for col in cat_cols_plus:
        v = safe_str(row.get(col))
        feats.append(float(cat_encoders[col].get(v, 0)))
        feat_names.append(col)

    return feats, feat_names, gid, sid


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print("Loading", RAW_PATH)
    rows, fieldnames = load_rows(RAW_PATH)
    print(f"Total rows: {len(rows)}")
    available = set(fieldnames)

    cause_col = CAUSE_COL_PRIMARY if CAUSE_COL_PRIMARY in available else CAUSE_COL_FALLBACK
    if cause_col not in available:
        raise SystemExit("[ERROR] CSV 中缺少原因列 Primary Accident Cause Code / Accident Cause Code")

    print("Label (cause) col:", cause_col)
    print(f"Loading group5 mapping from {GROUP5_JSON}")
    group5_map = load_group5_mapping(GROUP5_JSON)

    # 类别列（存在才用）
    cat_cols = [c for c in CATEGORICAL_BASE_COLS if c in available]

    # 追加 geo bins 作为类别特征（稳定 & 强）
    cat_cols_plus = list(cat_cols) + ["_geo_lat_bin", "_geo_lon_bin", "_geo_cell_id"]

    # 先预填 geo 字段，保证 encoder 能看到
    for r in rows:
        r["_geo_lat_bin"] = "__init__"
        r["_geo_lon_bin"] = "__init__"
        r["_geo_cell_id"] = "__init__"

    # 构建 encoder
    cat_encoders = build_cat_encoders(rows, cat_cols_plus)

    data = []
    group_counter = Counter()
    feature_names = None

    for r in rows:
        out = row_to_features_and_labels(r, cause_col, group5_map, cat_encoders, cat_cols_plus)
        if out is None:
            continue
        feats, fnames, gid, sid = out
        if feature_names is None:
            feature_names = fnames
        else:
            if len(fnames) != len(feature_names):
                continue
        data.append((feats, gid, sid))
        group_counter[gid] += 1

    if not data:
        raise SystemExit("[ERROR] no valid samples after applying group5 mapping")

    print(f"Unique group5 causes (in data): {len(group_counter)}")
    print(f"Valid samples: {len(data)}")

    indices = np.random.permutation(len(data))
    n = len(data)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    num_features = len(data[0][0])
    print(f"[INFO] num_features = {num_features}")

    def write_split(name, idx_list):
        path = os.path.join(OUT_DIR, f"{name}.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write("cause_id,severity_id," + ",".join([f"f{i}" for i in range(num_features)]) + "\n")
            for i in idx_list:
                feats, cid, sid = data[i]
                f.write(f"{cid},{sid}," + ",".join(map(lambda x: f"{float(x):.6g}", feats)) + "\n")
        print(f"Wrote {path} ({len(idx_list)} samples)")

    write_split("train", train_idx)
    write_split("val", val_idx)
    write_split("test", test_idx)

    # 归一化统计（训练集 mean/std）
    train_feats = np.array([data[i][0] for i in train_idx], dtype=np.float64)
    mean = train_feats.mean(axis=0)
    std = train_feats.std(axis=0)
    std[std < 1e-6] = 1.0

    metadata = {
        "num_causes": len(group_counter),
        "num_severity": 3,
        "num_features": num_features,
        "feature_names": feature_names if feature_names is not None else [f"f{i}" for i in range(num_features)],
        "cause2id": {str(i): i for i in sorted(group_counter.keys())},
        "cat_encoders": {k: list(v.keys()) for k, v in cat_encoders.items()},
        "geo_binning_enabled": bool(ENABLE_GEO_BINNING),
        "geo_bin_deg": float(GEO_BIN_DEG),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }

    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Wrote {meta_path}")

    print("group5_id counts:")
    for gid, cnt in sorted(group_counter.items()):
        print(f"  {gid}: {cnt}")

    print("Done.")


if __name__ == "__main__":
    main()