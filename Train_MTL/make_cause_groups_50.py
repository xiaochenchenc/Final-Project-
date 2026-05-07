"""
make_cause_groups_50.py
-----------------------
把 FRA 事故 Cause Code（300+ 类）“有逻辑地”聚合成 ~50 个组（默认 53 个，接近 50），用于更好训练。

输入：
  - Data/Train_Accident_Cause_Codes.xls   (列: Code, Description, Category, Title)
输出：
  - Data/cause_group50_mapping.csv        (raw_code -> group50_name -> group50_id)
  - Data/cause_group50_mapping.json
  - （可选）把你的事故数据文件加一列 group50_id（你在命令行指定）

用法示例：
  1) 只生成映射表（推荐先做这一步）
     python make_cause_groups_50.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data

  2) 生成映射表 + 给某个事故数据文件打上 group50_id
     python make_cause_groups_50.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data \
       --accident_csv Data/accidents.csv --code_col "Accident Cause Code" --out_csv Data/accidents_with_group50.csv

说明：
  - 规则逻辑：以官方 Category 为主，再对“样本多/语义强”的大类做关键词细分（Loading / Train handling / Rail defects / Switch&turnout / Switching rules / Wheels / Brakes / Truck / Coupler / Misc / Signal）。
  - 这样做能显著缓解：类别过多 + 长尾 + 结构化特征对细粒度 code 信息不足的问题。

注意：
  - 你训练时的 y_cause 必须对应 “raw_code”（如 H302/T314/E61C...）或你需要保留 raw_code 列，才能正确映射到 group50_id。
"""

import os
import re
import json
import argparse
import pandas as pd


def group50_from_row(category: str, title: str, desc: str) -> str:
    cat = (category or "").strip()
    text = f"{title or ''} {desc or ''}".lower()

    def has(*w): 
        return any(x in text for x in w)

    # 1) Loading Procedures -> 4 组
    if cat == "Loading Procedures":
        if has("load shifted", "shifted"):
            return "Loading: load shifted"
        if has("overloaded"):
            return "Loading: overloaded"
        if has("improperly loaded", "improper loaded"):
            return "Loading: improperly loaded"
        return "Loading: other"

    # 2) Train Handling / Train Make-Up -> 3 组
    if cat in ("Train Handling / Train Make-Up", "Train Handling / Train Make-up"):
        if has("buffing", "slack action"):
            return "Train handling: buffing/slack"
        if has("lateral drawbar"):
            return "Train handling: lateral drawbar"
        return "Train handling: other"

    # 3) Rail, Joint Bar and Rail Anchoring -> 3 组
    if cat == "Rail, Joint Bar and Rail Anchoring":
        if has("broken rail"):
            return "Rail defect: broken rail"
        if has("joint bar"):
            return "Rail defect: joint bar"
        return "Rail defect: other"

    # 4) Frogs, Switches and Track Appliances -> 4 组
    if cat == "Frogs, Switches and Track Appliances":
        if has("switch point"):
            return "Switch/turnout: switch point"
        if has("frog", "turnout"):
            return "Switch/turnout: frog/turnout"
        if has("run through"):
            return "Switch/turnout: run-through"
        return "Switch/turnout: other"

    # 5) Track Geometry -> 4 组
    if cat == "Track Geometry":
        if has("wide gage", "wide gauge"):
            return "Track geometry: wide gauge"
        if has("cross level"):
            return "Track geometry: cross level"
        if has("alignment"):
            return "Track geometry: alignment"
        return "Track geometry: other"

    # 6) General Switching Rules -> 4 组
    if cat == "General Switching Rules":
        if has("cars left foul", "left out of clear", "left foul"):
            return "Switching rules: cars left foul"
        if has("shoving movement"):
            return "Switching rules: shoving movement"
        if has("coupling speed"):
            return "Switching rules: coupling speed"
        return "Switching rules: other"

    # 7) Miscellaneous -> 5 组
    if cat == "Miscellaneous":
        if has("highway user"):
            return "Misc: highway user"
        if has("vandalism"):
            return "Misc: vandalism"
        if has("snow", "ice", "mud", "gravel", "sand", "flood", "washout", "slide"):
            return "Misc: environment"
        if has("fire"):
            return "Misc: fire"
        return "Misc: other"

    # 8) Signal and Communication -> 2 组
    if cat == "Signal and Communication":
        if has("radio"):
            return "Signal/comm: radio"
        return "Signal/comm: other"

    # 9) Wheels -> 3 组
    if cat == "Wheels":
        if has("broken rim"):
            return "Wheels: broken rim"
        if has("worn flange", "flange"):
            return "Wheels: flange"
        return "Wheels: other"

    # 10) Brake + Brakes, Use of -> 4 组
    if cat in ("Brake", "Brakes, Use of"):
        if has("hand brake"):
            return "Brakes: hand brake"
        if has("brake valve"):
            return "Brakes: valve"
        if has("brake pipe"):
            return "Brakes: brake pipe"
        return "Brakes: other"

    # 11) Coupler and Draft System -> 4 组
    if cat == "Coupler and Draft System":
        if has("knuckle"):
            return "Coupler: knuckle"
        if has("draft gear"):
            return "Coupler: draft gear"
        if has("mismatch"):
            return "Coupler: mismatch"
        return "Coupler: other"

    # 12) Truck Components -> 4 组
    if cat == "Truck Components":
        if has("hunting"):
            return "Truck: hunting"
        if has("bolster"):
            return "Truck: bolster"
        return "Truck: other"

    # 其他类别：直接用官方 Category（已经有逻辑）
    return cat


def build_mapping(codes_xls: str) -> pd.DataFrame:
    xls = pd.ExcelFile(codes_xls)
    # 你的文件数据在 Sheet1
    df = pd.read_excel(xls, sheet_name="Sheet1")
    df.columns = [str(c).strip() for c in df.columns]

    required = {"Code", "Category", "Title", "Description"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Expected columns {sorted(required)} but got {list(df.columns)}")

    df["raw_code"] = df["Code"].astype(str).str.strip()
    df["group50_name"] = df.apply(lambda r: group50_from_row(r["Category"], r["Title"], r["Description"]), axis=1)

    # 分配 group_id（稳定：按名字排序）
    names = sorted(df["group50_name"].unique().tolist())
    name2id = {n: i for i, n in enumerate(names)}
    df["group50_id"] = df["group50_name"].map(name2id).astype(int)

    # 输出列
    out = df[["raw_code", "Title", "Category", "Description", "group50_name", "group50_id"]].copy()
    return out.sort_values(["group50_id", "raw_code"]).reset_index(drop=True)


def apply_mapping_to_accidents(accident_csv: str, code_col: str, mapping_df: pd.DataFrame) -> pd.DataFrame:
    m = dict(zip(mapping_df["raw_code"], mapping_df["group50_id"]))
    df = pd.read_csv(accident_csv)

    if code_col not in df.columns:
        raise ValueError(f"accident_csv missing column: {code_col}. Available: {list(df.columns)[:30]}...")

    df["group50_id"] = df[code_col].astype(str).str.strip().map(m).fillna(-1).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes_xls", type=str, default="Data/Train_Accident_Cause_Codes.xls")
    ap.add_argument("--out_dir", type=str, default="Data")

    ap.add_argument("--accident_csv", type=str, default=None, help="optional: your accident dataset CSV to add group50_id")
    ap.add_argument("--code_col", type=str, default="Accident Cause Code", help="column name for cause code in accident_csv")
    ap.add_argument("--out_csv", type=str, default=None, help="output accident csv with group50_id (required if --accident_csv set)")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mapping = build_mapping(args.codes_xls)

    out_csv = os.path.join(args.out_dir, "cause_group50_mapping.csv")
    out_json = os.path.join(args.out_dir, "cause_group50_mapping.json")

    mapping.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {r["raw_code"]: int(r["group50_id"]) for _, r in mapping[["raw_code", "group50_id"]].iterrows()},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[OK] mapping saved:\n  - {out_csv}\n  - {out_json}")
    print(f"[INFO] group count = {mapping['group50_id'].nunique()} (target ~50)")
    print("[INFO] preview:")
    print(mapping.head(12).to_string(index=False))

    if args.accident_csv:
        if not args.out_csv:
            raise ValueError("--out_csv is required when --accident_csv is set")
        out_df = apply_mapping_to_accidents(args.accident_csv, args.code_col, mapping)
        out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] accidents with group50_id saved: {args.out_csv}")
        print("[INFO] group50_id value counts (top 10):")
        print(out_df["group50_id"].value_counts().head(10))


if __name__ == "__main__":
    main()
