import csv

# 查看CSV文件结构
csv_path = "Data/raw/data_raw.csv"

with open(csv_path, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    row = next(reader)
    
    print(f"总列数: {len(row.keys())}")
    print("\n所有列名:")
    for i, key in enumerate(row.keys(), 1):
        print(f"{i:3d}. {key}")
    
    print("\n\n关键字段示例值:")
    important_cols = [
        'Accident Type Code', 'Accident Type', 
        'Cause Code', 'Cause',
        'Total Damage', 'Total Cars', 'Total Cars Damaged',
        'Total Injured', 'Total Killed',
        'Narrative'
    ]
    
    for col in important_cols:
        if col in row:
            val = str(row[col])[:80] if row[col] else "空"
            print(f"{col}: {val}")
        else:
            print(f"{col}: 不存在")

