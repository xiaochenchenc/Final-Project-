#!/usr/bin/env python3
"""
将细粒度致因映射为粗粒度类别。

用法：
  python Data_Process/merge_cause_to_coarse.py \
    --cause_xls Data/Train_Accident_Cause_Codes.xls \
    --processed_dir Data/processed \
    --out_dir Data/processed_coarse 

脚本步骤：
 1. 读取 processed/metadata.json 中的 `cause2id`，构建 id -> code 映射
 2. 读取 Excel 表（支持 Code/Title/Category 列），把 Code 解析为与 metadata 中一致的 code 字符串
 3. 用 Excel 的 `Category`（或 `Title`）作为粗粒度标签，将原始 numeric cause_id 映射到 coarse label
 4. 生成新的 CSV（train/val/test）并写入 out_dir，同时生成新的 metadata.json（num_causes, cause2id）

依赖：pandas（读取 Excel）
如果环境没有 pandas，请先运行 `pip install pandas openpyxl`。
"""

import argparse
import json
import os
import re
from collections import OrderedDict

def parse_code_cell(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    # normalize: remove non-alnum prefix/suffix
    m = re.search(r"[A-Za-z0-9]+", s)
    if not m:
        return None
    return m.group(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cause_xls", type=str, default="Data/Train_Accident_Cause_Codes.xls")
    parser.add_argument("--processed_dir", type=str, default="Data/processed")
    parser.add_argument("--out_dir", type=str, default="Data/processed_coarse")
    parser.add_argument("--use_title", action="store_true", help="Use Title instead of Category for coarse labels")
    parser.add_argument("--other_label", type=str, default="__OTHER__")
    args = parser.parse_args()

    try:
        import pandas as pd
    except Exception as e:
        print("ERROR: pandas required. Install with: pip install pandas openpyxl")
        raise

    os.makedirs(args.out_dir, exist_ok=True)

    # load metadata
    meta_path = os.path.join(args.processed_dir, "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    cause2id = meta.get("cause2id", {})
    # build id -> code
    id2code = {int(v): k for k, v in cause2id.items()}

    print(f"Loaded metadata: {len(id2code)} cause codes")

    # read excel
    xls_path = args.cause_xls
    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"Cause xls not found: {xls_path}")

    xls = pd.ExcelFile(xls_path)
    best_df = None
    for sh in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sh)
        cols = [str(c).strip() for c in df.columns]
        df.columns = cols
        if set(["Code"]).issubset(set(cols)) and ("Category" in cols or "Title" in cols):
            best_df = df
            break
    if best_df is None:
        raise ValueError("Cannot find sheet with Code and Category/Title columns in cause xls")

    # build code -> coarse label
    code2coarse = {}
    label_col = "Title" if args.use_title else "Category" if "Category" in best_df.columns else "Title"
    for _, row in best_df.iterrows():
        raw = row.get("Code")
        code = parse_code_cell(raw)
        if code is None:
            continue
        label = row.get(label_col)
        if pd.isna(label):
            continue
        label = str(label).strip()
        if not label:
            continue
        code2coarse[code] = label

    print(f"Parsed {len(code2coarse)} code->coarse mappings from Excel (using {label_col})")

    # map existing numeric ids to coarse labels
    id2coarse = {}
    unmapped = set()
    for nid, code in id2code.items():
        if code in code2coarse:
            id2coarse[nid] = code2coarse[code]
        else:
            unmapped.add(nid)

    print(f"Mapped {len(id2coarse)} numeric ids to coarse labels, {len(unmapped)} unmapped")

    # decide coarse label vocabulary
    coarse_set = OrderedDict()
    for v in id2coarse.values():
        if v not in coarse_set:
            coarse_set[v] = None
    # add OTHER label
    other_label = args.other_label
    if other_label not in coarse_set:
        coarse_set[other_label] = None

    # assign ids
    for i, k in enumerate(list(coarse_set.keys())):
        coarse_set[k] = i

    print(f"Coarse vocab size: {len(coarse_set)}")

    # build mapping old numeric id -> new coarse id
    old2new = {}
    for nid in id2code.keys():
        if nid in id2coarse:
            old2new[nid] = coarse_set[id2coarse[nid]]
        else:
            old2new[nid] = coarse_set[other_label]

    # process csv files
    for split in ["train", "val", "test"]:
        in_path = os.path.join(args.processed_dir, f"{split}.csv")
        out_path = os.path.join(args.out_dir, f"{split}.csv")
        if not os.path.exists(in_path):
            print(f"Skip missing: {in_path}")
            continue
        df = pd.read_csv(in_path, encoding="utf-8-sig")
        # assume first column is cause_id numeric
        if "cause_id" in df.columns:
            df["cause_id"] = df["cause_id"].astype(int).map(old2new)
        else:
            # fallback to first column
            col0 = df.columns[0]
            df[col0] = df[col0].astype(int).map(old2new)
            df = df.rename(columns={col0: "cause_id"})
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Wrote {out_path} ({len(df)} rows)")

    # write new metadata
    new_meta = dict(meta)
    new_meta["num_causes"] = len(coarse_set)
    # build cause2id mapping
    new_meta["cause2id"] = {k: int(v) for k, v in coarse_set.items()}
    new_meta_path = os.path.join(args.out_dir, "metadata.json")
    with open(new_meta_path, "w", encoding="utf-8") as f:
        json.dump(new_meta, f, ensure_ascii=False, indent=2)
    print(f"Wrote new metadata: {new_meta_path}")


if __name__ == "__main__":
    main()
