import csv

file_name="./data_2.csv"
ACCAUSE_Code=dict()
with open(file_name,encoding="UTF-8-sig") as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        # if row['Primary Accident Cause Code'] not in ACCAUSE_Code:
        ACCAUSE_Code[row['Primary Accident Cause Code']]=row['Primary Accident Cause']
with open("./ACCAUSE2.txt","a",encoding="utf-8") as f:
    for i in ACCAUSE_Code:
        f.write(i+" "+ACCAUSE_Code[i])
        f.write("\n")


# with open(file_name,encoding="UTF-8-sig") as csvfile:
#     reader = csv.DictReader(csvfile)
#     for row in reader:
#         if row['Primary Accident Cause Code'] =="":
#            print(row)