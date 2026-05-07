"""
make_cause_groups_5.py
----------------------
按 Accident Cause Code 的首字母分成 5 类：

H -> Human/Operations
T -> Track/Way&Structure
E -> Equipment/Mechanical
S -> Signal/Comm/Control
M -> Misc/External/Other

输入：
  - Data/Train_Accident_Cause_Codes.xls
输出：
  - Data/cause_group5_mapping.csv
  - Data/cause_group5_mapping.json
可选：
  - 给事故CSV新增 group5_id 列
"""

import os
import json
import argparse
import pandas as pd

GROUPS = [
    "Human/Operations",        # 0 -> H
    "Track/Way&Structure",     # 1 -> T
    "Equipment/Mechanical",    # 2 -> E
    "Signal/Comm/Control",     # 3 -> S
    "Misc/External/Other"      # 4 -> M / unknown
]
NAME2ID = {n: i for i, n in enumerate(GROUPS)}

PREFIX2NAME = {
    "H": "Human/Operations",
    "T": "Track/Way&Structure",
    "E": "Equipment/Mechanical",
    "S": "Signal/Comm/Control",
    "M": "Misc/External/Other"
}

def group5_from(code: str) -> str:
    if not isinstance(code, str) or len(code.strip()) == 0:
        return "Misc/External/Other"
    prefix = code.strip()[0].upper()
    return PREFIX2NAME.get(prefix, "Misc/External/Other")

def build_mapping(codes_xls: str) -> pd.DataFrame:
    xls = pd.ExcelFile(codes_xls)
    sheet = "Sheet1" if "Sheet1" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]

    required = {"Code", "Title", "Category", "Description"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Expected columns {sorted(required)} but got {list(df.columns)}")

    df["raw_code"] = df["Code"].astype(str).str.strip().str.upper()
    df["group5_name"] = df["raw_code"].apply(group5_from)
    df["group5_id"] = df["group5_name"].map(NAME2ID).astype(int)

    out = df[["raw_code", "Title", "Category", "Description", "group5_name", "group5_id"]].copy()
    return out.sort_values(["group5_id", "raw_code"]).reset_index(drop=True)

def apply_mapping_to_accidents(accident_csv: str, code_col: str, mapping_df: pd.DataFrame) -> pd.DataFrame:
    m = dict(zip(mapping_df["raw_code"], mapping_df["group5_id"]))
    df = pd.read_csv(accident_csv)
    if code_col not in df.columns:
        raise ValueError(f"accident_csv missing column: {code_col}. Available: {list(df.columns)[:40]}...")

    df["group5_id"] = df[code_col].astype(str).str.strip().str.upper().map(m).fillna(4).astype(int)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes_xls", type=str, default="Data/Train_Accident_Cause_Codes.xls")
    ap.add_argument("--out_dir", type=str, default="Data")
    ap.add_argument("--accident_csv", type=str, default=None)
    ap.add_argument("--code_col", type=str, default="Accident Cause Code")
    ap.add_argument("--out_csv", type=str, default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mapping = build_mapping(args.codes_xls)

    out_csv = os.path.join(args.out_dir, "cause_group5_mapping.csv")
    out_json = os.path.join(args.out_dir, "cause_group5_mapping.json")

    mapping.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({r["raw_code"]: int(r["group5_id"]) for _, r in mapping[["raw_code", "group5_id"]].iterrows()},
                  f, ensure_ascii=False, indent=2)

    print(f"[OK] mapping saved:\n  - {out_csv}\n  - {out_json}")
    print(f"[INFO] group count = {mapping['group5_id'].nunique()} (expected 5)")
    print("[INFO] group5 distribution in code table:")
    print(mapping["group5_name"].value_counts().to_string())

    if args.accident_csv:
        if not args.out_csv:
            raise ValueError("--out_csv is required when --accident_csv is set")
        out_df = apply_mapping_to_accidents(args.accident_csv, args.code_col, mapping)
        out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] accidents with group5_id saved: {args.out_csv}")
        print("[INFO] group5_id value counts:")
        print(out_df["group5_id"].value_counts().sort_index().to_string())

if __name__ == "__main__":
    main()