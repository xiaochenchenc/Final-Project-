import tqdm
import json
import csv
import re

def add_blank_pre(text):
    def no_space(char,prev_char):
        return char in set(',.!?()') and prev_char!=" "
    out=[" "+ char if i>0 and no_space(char,text[i-1]) else char for i,char in enumerate(text)]
    return "".join(out)
def add_blank_beh(text):
    def no_space(char,beh_char):
        return char in set(',.!?()') and beh_char!=" "
    out=[char+" " if i<len(text)-1 and no_space(char,text[i+1]) else char for i,char in enumerate(text)]
    return "".join(out)
def get_weather(code):
    if code == "1":
        return "clear"
    elif code == "2":
        return "cloudy"
    elif code == "3":
        return "rain"
    elif code == "4":
        return "fog"
    elif code == "5":
        return "sleet"
    else:
        return "snow"

def get_Type_accident(code):
    if code=="1":
        return "Derailment"
    elif code=="2":
        return "Head on collision"
    elif code=="3":
        return "Rearend collision"
    elif code=="4":
        return "Side collision"
    elif code=="5":
        return "Raking collision"
    elif code=="6":
        return "Broken train collision"
    elif code=="7":
        return "Hwy-rail crossing narr"
    elif code=="8":
        return "RR Grade Crossing"
    elif code=="9":
        return "Obstruction"
    elif code=="10":
        return "Explosive-detonation"
    elif code=="11":
        return "fire/violent rupture"
    else:
        return "Other impacts"

def get_VISIBLTY(code):
    if code=="1":
        return "dawn"
    elif code=="2":
        return "day"
    elif code=="3":
        return "dusk"
    else:
        return "dark"

def get_TRNDIR(code):
    if code=="1":
        return "north"
    elif code=="2":
        return "south"
    elif code=="3":
        return "east"
    else:
        return "west"
def get_CAUSE(cause):
    list1=["T001","T002","T099"]
    list2=["T101","T102","T103","T106","T108","T109","T110","T111","T112","T113","T199"]
    list3=[ "T201","T202", "T204","T207","T210","T211","T212","T220","T221","T222"]
    list4=["T205","T206"]
    list5=["T215","T216"]
    list6=[ "T309","T310","T311","T313","T314","T315","T316","T319","T399"]
    list7=[ "M101","M103","M105","M199"]
    list8=[ "M302","M303","M304","M308","M399"]
    list9=[ "M402","M404","M405","M407","M503"]
    list10=[ "M408","M409","M411"]
    list11=[ "M501","M504"]
    list12=[ "H018","H019","H020","H021","H025","H099"]
    list13=[ "H022","H017"]
    list14=["H210","H211","H212"]
    list15=["H306","H307","H309"]
    list16=["H403","H404","H499"]
    list17=[ "H503","H504"]
    list18=["H505","H506","H507"]
    list19=[ "H513","H514","H522","H525","H524","H599"]
    list20=[ "H601","H602","H603","H604","H605","H607","H699"]
    list21=[ "H702","H703","H704","H799"]
    list22=[ "H993","H995", "H997", "H999"]
    list23=[ "E00C","E04C","E06C","E08C"]
    list24=[ "E21C","E22C"]
    list25=[ "E23C","E24C"]
    list26=["E31C","E32C"]
    list27=["E40C","E41C"]
    list28=[ "E44C","E46C"]
    list29=[ "E52C","E53C","E54C"]
    list30=[ "E60C","E61C","E62C","E64C","E64L"]
    list31=[ "E67C","E68C", "E69C"]
    list32=[ "E4TC","E4BC"]
    list33=[ "S006","S007","S016","S011"]
    if cause in list1:
        return "MY01"
    elif (cause in list2) or (cause in list4) :
        return "MY02"
    elif cause in list3:
        return "MY03"
    # elif cause in list4:
    #     return "MY04"
    elif cause in list5:
        return "MY05"
    elif cause in list6:
        return "MY06"
    elif cause in list7:
        return "MY07"
    elif cause in list8:
        return "MY08"
    elif cause in list9:
        return "MY09"
    elif cause in list10:
        return "MY10"
    elif cause in list11:
        return "MY11"
    elif cause in list12:
        return "MY12"
    elif cause in list13:
        return "MY13"
    elif cause in list14:
        return "MY14"
    elif cause in list15:
        return "MY15"
    elif cause in list16:
        return "MY16"
    elif cause in list17:
        return "MY17"
    elif cause in list18:
        return "MY18"
    elif cause in list19:
        return "MY19"
    elif cause in list20:
        return "MY20"
    elif cause in list21:
        return "MY21"
    elif cause in list22:
        return "MY22"
    elif cause in list23:
        return "MY23"
    elif cause in list24:
        return "MY24"
    elif cause in list25:
        return "MY25"
    elif cause in list26:
        return "MY26"
    elif cause in list27:
        return "MY27"
    elif cause in list28:
        return "MY28"
    elif cause in list29:
        return "MY29"
    elif cause in list30:
        return "MY30"
    elif cause in list31:
        return "MY31"
    elif cause in list32:
        return "MY32"
    elif cause in list33:
        return "MY33"
    else:
        return cause





def Merge_data(read_path,write_path):
    with open(read_path, encoding="UTF-8-sig") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm.tqdm(reader):
            temp=dict()
            temp["INCDTNO"] = row["INCDTNO"]
            temp["RAILROAD"]=row["RAILROAD"]
            temp["date"]=row["YEAR4"]+"."+row["MONTH"]+"."+row["DAY"]
            temp["AMPM"]=row["AMPM"]
            temp["Type_accident"]=get_Type_accident(row["TYPE"])
            temp["STATION"] = row["STATION"]
            temp["TRKNAME"]=row["TRKNAME"]
            temp["Latitude"]=row["Latitude"]
            temp["Longitud"]=row["Longitud"]
            temp["TEMP"]=row["TEMP"]
            temp["CARS"]= row["CARS"]
            temp["STATE"]=row["STATE"]
            temp["TRNNBR"]=row["TRNNBR"]
            temp["CARSDMG"] = row["CARSDMG"]
            temp["CARSHZD"] = row["CARSHZD"]
            temp["VISIBLTY"]  = get_VISIBLTY(row["VISIBLTY"])
            temp["WEATHER"] =get_weather(row["WEATHER"])
            temp["TRNSPD"] = row["TRNSPD"]
            temp["TYPSPD"] = row["TYPSPD"]
            temp["TRNDIR"] = get_TRNDIR(row["TRNDIR"])
            temp["TONS"] = row["TONS"]
            temp["CAUSE"] = row["CAUSE"]
            temp["HIGHSPD"] = row["HIGHSPD"]
            temp["NARRLEN"] = row["NARRLEN"]
            temp["COUNTY"] = row["COUNTY"]
            narrative=(row["NARR1"]+row["NARR2"]+row["NARR3"]\
                      +row["NARR4"]+row["NARR5"]+row["NARR6"]\
                      +row["NARR7"]+row["NARR8"]+row["NARR9"]+row["NARR10"]+row["NARR11"]+row["NARR12"]+row["NARR13"]\
                      +row["NARR14"]+row["NARR15"]).replace('\n','').replace('\r','').replace('\t','')
            narrative=add_blank_pre(narrative)
            narrative=add_blank_beh(narrative)
            temp["narrative"]=narrative
            with open(write_path, "a", encoding="utf-8") as f:
                json.dump(temp,f,ensure_ascii=False)
                f.write("\n")
                f.close()

def Delete_data(read_path,write_path):
    read_file=open(read_path,"r",encoding="utf-8").readlines()
    sets=set()
    nums=0
    for line in tqdm.tqdm(read_file):
        event=json.loads(line)
        if event["INCDTNO"] not in sets:
            sets.add(event["INCDTNO"])
            with open(write_path, "a", encoding="utf-8") as f:
                json.dump(event, f, ensure_ascii=False)
                f.write("\n")
                f.close()
                nums+=1
    print(f"总计:{nums}条数据")
def Delete_data_CAUSE(read_path,write_path):
    read_file=open(read_path,"r",encoding="utf-8").readlines()
    sets=["H215","H204","H216","M205","H203","E642","E92C","","M505","M507","M599","M299","M401","E09C","E49C","E99C","E99L","S099","E79L","E29C","T299","H399","T403","H301","H508","T499",
          "M202","E39C","E4TC","E4BC"]
    nums=0
    for line in tqdm.tqdm(read_file):
        event=json.loads(line)
        if event["CAUSE"] not in sets:
            with open(write_path, "a", encoding="utf-8") as f:
                json.dump(event, f, ensure_ascii=False)
                f.write("\n")
                f.close()
                nums+=1
    print(f"总计:{nums}条数据")

def Delete_data_len(read_path,write_path):
    read_file = open(read_path, "r", encoding="utf-8").readlines()
    nums=0
    for line in tqdm.tqdm(read_file):
        event = json.loads(line)
        if event["NARRLEN"]!='0':
            with open(write_path, "a", encoding="utf-8") as f:
                json.dump(event, f, ensure_ascii=False)
                f.write("\n")
                f.close()
                nums += 1
    print(f"总计:{nums}条数据")

def data_splicing(read_path,write_path):
    read_file = open(read_path, "r", encoding="utf-8").readlines()
    for line in tqdm.tqdm(read_file):
        event=json.loads(line)
        splice_text=dict()
        splice_text_date="<Date> "+event["date"]+" "+event["AMPM"]+" "
        splice_text_county="<county> "+event["COUNTY"]+" "
        splice_text_STATE = "<STATE> " + event["STATE"] + " "
        splice_text_STATION = "<STATION> "+event["STATION"]+" "

        if event["TRKNAME"]!="":
            splice_text_TRKNAME="<TRKNAME> "+event["TRKNAME"]+" "
        else:
            splice_text_TRKNAME = "<TRKNAME> " + "empty" + " "
        if event["Latitude"]!="":
            splice_text_Latitude = "<Latitude> " +(" ".join(event["Latitude"])) + " "
        else:
            splice_text_Latitude = "<Latitude> " + "empty" + " "
        if event["Longitud"] != "":
            splice_text_Longitud = "<Longitud> " +(" ".join(event["Longitud"])) + " "
        else:
            splice_text_Longitud = "<Longitud> " + "empty" + " "
        if event["TRNNBR"] != "":
            splice_text_TRNNBR = "<TRNNBR> " + event["TRNNBR"] + " "
        else:
            splice_text_TRNNBR = "<TRNNBR> " + "empty" + " "

        splice_text_VISIBLTY = "<VISIBLTY> "+event["VISIBLTY"]+" "
        splice_text_WEATHER = "<WEATHER> "+event["WEATHER"]+" "
        splice_text_TEMP="<TEMP> "+event["TEMP"]+" "
        splice_text_TRNSPD = "<TRNSPD> "+event["TRNSPD"]+" "
        splice_text_HIGHSPD = "<HIGHSPD> "+event["HIGHSPD"]+" "
        splice_text_CARS = "<CARS> "+event["CARS"]+" "
        splice_text_Type_accident = "<Type_accident> "+event["Type_accident"]+" "
        splice_text_narrative = "<narrative> "+event["narrative"]
        splice_text["splice_text"]=splice_text_date\
                                   +splice_text_county\
                                   +splice_text_STATE\
                                   +splice_text_STATION\
                                   +splice_text_TRKNAME\
                                   +splice_text_Latitude\
                                   +splice_text_Longitud\
                                   +splice_text_TRNNBR\
                                   +splice_text_VISIBLTY\
                                   +splice_text_WEATHER\
                                   +splice_text_TEMP\
                                   +splice_text_TRNSPD \
                                   +splice_text_HIGHSPD \
                                   +splice_text_CARS+\
                                   splice_text_Type_accident +\
                                   splice_text_narrative
        splice_text["CAUSE"]=get_CAUSE(event["CAUSE"])
        cause_norm = splice_text["CAUSE"].strip().upper().replace(" ", "")
        cause_parent = re.sub(r'[A-Z]$', '', cause_norm)  # E09L -> E09, E09 -> E09
        splice_text["CAUSE"] = cause_parent

        with open(write_path, "a", encoding="utf-8") as f:
            json.dump(splice_text, f, ensure_ascii=False)
            f.write("\n")
            f.close()

def add_label(read_path,write_path):
    read_file = open(read_path, "r", encoding="utf-8").readlines()
    labels=open("../Data/Data_train/新字典.txt","r",encoding="utf-8").readlines()
    label_dic={}
    num=0
    for label in labels:
        label_list=label.strip("\n").split(":")
        label_dic[label_list[0]]=int(label_list[1])


    for line in tqdm.tqdm(read_file):
        event = json.loads(line)
        event["label"]=label_dic[event["CAUSE"]]
        with open(write_path,"a",encoding="utf-8") as f:
            json.dump(event,f,ensure_ascii=False)
            f.write("\n")
            num+=1
    print(f"完成添加条数:{num}")
def Delete_data_CAUSE_Count(read_path,write_path,count_path):
    read_file = open(read_path, "r", encoding="utf-8").readlines()
    read_count=open(count_path,"r",encoding="utf-8").readlines()
    sum=dict()
    nums=0
    for line in read_count:
        line=line.strip("\n").split(" ")
        sum[line[0]]=int(line[1])
    for line in tqdm.tqdm(read_file):
        event = json.loads(line)
        if sum[event["CAUSE"]] >100:
            with open(write_path, "a", encoding="utf-8") as f:
                json.dump(event, f, ensure_ascii=False)
                f.write("\n")
                f.close()
                nums += 1
    print(f"总计:{nums}条数据")
def add_label(read_path,write_path):
    read_file = open(read_path, "r", encoding="utf-8").readlines()
    labels=open("../Data/新字典.txt","r",encoding="utf-8").readlines()
    label_dic={}
    num=0
    for label in labels:
        label_list=label.strip("\n").split(":")
        label_dic[label_list[0]]=int(label_list[1])


    for line in tqdm.tqdm(read_file):
        event = json.loads(line)
        event["label"]=label_dic[event["CAUSE"]]
        with open(write_path,"a",encoding="utf-8") as f:
            json.dump(event,f,ensure_ascii=False)
            f.write("\n")
            num+=1
    print(f"完成添加条数:{num}")
def train_test_valid_data_split():
    path= '../Data/Data_MyType/data_splice_label.json'
    train_path= '../Data/Data_MyType/train.json'
    test_path='../Data/Data_MyType/test.json'
    valid_path= '../Data/Data_MyType/valid.json'
    events=open(path,"r",encoding="utf-8").readlines()
    num=0
    train_num=0
    test_num=0
    valid_num=0
    for event in events:
        temp=json.loads(event)
        if num<80000:
            with open(train_path,"a",encoding="utf-8") as f:
                json.dump(temp,f,ensure_ascii=False)
                f.write("\n")
                train_num+=1
        elif num<90000:
            with open(valid_path, "a", encoding="utf-8") as f:
                json.dump(temp, f, ensure_ascii=False)
                f.write("\n")
                valid_num+=1
        else:
            with open(test_path, "a", encoding="utf-8") as f:
                json.dump(temp, f, ensure_ascii=False)
                f.write("\n")
                test_num+=1
        num+=1
    print(f"总数据量：{num}")
    print(f"训练集数据量：{train_num}")
    print(f"测试集数据量：{test_num}")
    print(f"验证集数据量：{valid_num}")
if __name__ == '__main__':
    # Merge_data("../Data/data.csv","../Data/data.json")
    # Delete_data("../Data/data.json","../Data/data_new_mytype.json")
    # Delete_data_CAUSE("../Data/data_new_mytype.json", "../Data/data_new2_mytype.json")
    # Delete_data_len("../Data/data_new2_mytype.json", "../Data/data_new_len_mytype.json")
    # Delete_data_CAUSE_Count("../Data/data_new_len_mytype.json","../Data/data_new_len_2_mytype.json","./事故原因分布统计.txt")

    # 这里没有进行上一行
    data_splicing("../Data/data_new_len_mytype.json", "../Data/data_splice.json")
    add_label("../Data/data_splice.json","../Data/Data_MyType/data_splice_label.json")
    train_test_valid_data_split()
    print()