from DataSet import *
from EncoderDecoder import *
from utils_cnn import *
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score,classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from d2l import  torch as d2l
np.set_printoptions(threshold=np.inf)
def predict(net,valid_set,device):
        net.eval()
        nums = 0
        correct = 0
        for batch in tqdm.tqdm(valid_set):
            x, x_valid_len, y = [i.to(device) for i in batch]
            y_hat = net(x, x_valid_len)
            correct += (y == y_hat.argmax(1)).sum()
            nums += len(y)
        return correct, nums

def valid_Macro(net,valid_set,device):
    net.eval()
    y_hat_list=[]
    y_list=[]
    label_lists = ["MY01", "MY02", "MY03", "MY05", "T217", "T303", "T305", "T307", "T308", "MY06", "T404", "MY07",
                   "M201", "M203", "M204", "MY08", "MY09",
                   "M406", "M502", "MY10", "MY11", "MY12", "MY13", "MY14", "H221", "H302", "H303", "H305", "MY15",
                   "H310", "H312", "H313", "H318", "H401", "H402", "MY16",
                   "MY17", "MY18", "MY19", "MY20", "H701", "MY21", "MY22", "MY23", "E07C", "MY24", "MY25", "E30C",
                   "MY26", "E33C", "E34C", "MY27", "MY28",
                   "E51C", "MY29", "MY30", "MY31", "E71L", "E73L", "E74L", "E78L", "MY33"]
    for batch in tqdm.tqdm(valid_set):
        x, x_valid_len, y = [i.to(device) for i in batch]
        y_hat=net(x,x_valid_len)
        y_hat_list.extend(item.cpu().numpy() for item in y_hat.argmax(1))
        y_list.extend(item.cpu().numpy() for item in y)
    precision = precision_score(y_list,y_hat_list, average='weighted')
    recall = recall_score(y_list, y_hat_list, average='weighted')
    f1 = f1_score(y_list, y_hat_list, average='weighted')
    accurcay = accuracy_score(y_list, y_hat_list)
    print(classification_report(y_list, y_hat_list,digits=4))
    con_mat = confusion_matrix(y_list, y_hat_list)
    con_mat_norm = con_mat.astype('float') / con_mat.sum(axis=1)[:, np.newaxis]  # 归一化
    con_mat_norm = np.around(con_mat_norm, decimals=2)
    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(con_mat_norm, cmap="Blues", xticklabels=label_lists, yticklabels=label_lists, annot=False)
    plt.yticks(rotation=360)
    plt.show()
    return precision,recall,f1,accurcay



# 测试绘图函数，并无实际作用
def valid_Macro2(net,valid_set,device):
    net.eval()
    for batch in tqdm.tqdm(valid_set):
        x, x_valid_len, y = [i.to(device) for i in batch]
        y_hat=net(x,x_valid_len)
        print(y_hat.argmax(1))
        # print(net.encoder.attention_weights_cbam_spatial[0].shape)
    lists=['<Date>', '2004.4.5', 'AM', '<county>', 'LA', 'SALLE', '<STATE>', '17', '<STATION>', 'OTTAWA', '<TRKNAME>', 'SILICA', 'LEAD', '<Latitude>', '0', '<Longitud>', '0', '<TRNNBR>', 'JOB', '<VISIBLTY>', 'day', '<WEATHER>', 'clear', '<TEMP>', '45', '<TRNSPD>', '7', '<HIGHSPD>', '7', '<CARS>', '0', '<Type_accident>', 'Derailment', '<narrative>', 'TRAIN', 'OPERATING', 'IN', 'NORMAL', 'MOVEMENT', 'AROUND', '5', 'DEGREE', 'CURVE', '.', 'WIDE', 'GAUGE', 'CAUSED', 'WHEEL', 'TO', 'DERAIL', 'AND', 'ROLLED', 'THE', 'RAIL', '.', 'THE', 'TRAIN', 'WENT', 'INTO', 'EMERGENCY', '.', 'BRAKE', 'APPLICATION', 'AT', 'THE', 'SAME', 'TIME', 'THE', 'ENGINEER', 'ATTEMPTED', 'TO', 'STOP', '.', 'NO', 'DIESEL', 'FUEL', 'LEAKAGE', '.', 'NO', 'HAZARDOUS', 'MATERIALS', 'INVOLVED', '-', 'NO', 'DRUGS', 'OR', 'ALCOHOL', 'INVOLVED', '.', '<EOS>']
    plt.figure(figsize=(30,30))
    ax = sns.heatmap(net.encoder.attention_weights_cbam_spatial[0].squeeze(0).cpu().detach().numpy()[:,0:90], cmap="Blues", annot=False,xticklabels=lists,yticklabels=["layer1"], square=True)
    plt.yticks(rotation=360)
    plt.figure(figsize=(30, 30))
    ax = sns.heatmap(net.encoder.attention_weights_cbam_spatial[1].squeeze(0).cpu().detach().numpy()[:,0:90], cmap="Blues", annot=False,xticklabels=lists,yticklabels=["layer2"],square=True)
    plt.yticks(rotation=360)
    plt.figure(figsize=(30, 30))
    ax = sns.heatmap(net.encoder.attention_weights_cbam_spatial[2].squeeze(0).cpu().detach().numpy()[:,0:90], cmap="Blues", annot=False,xticklabels=lists,yticklabels=["layer3"], square=True)
    plt.yticks(rotation=360)
    plt.figure(figsize=(30, 30))
    ax = sns.heatmap(net.encoder.attention_weights_cbam_spatial[3].squeeze(0).cpu().detach().numpy()[:,0:90], cmap="Blues", annot=False,xticklabels=lists,yticklabels=["layer4"],square=True)
    plt.yticks(rotation=360)
    plt.show()


if __name__ == '__main__':
    valid_path = "../Data/Data_MyType/test.json"
    emb_pat = "../Word2Vec/word2vec_128.model"
    seed_everything()
    vocab = EmbGensim(emb_pat)
    valid_data_set = RailDataset(valid_path, 256, vocab)
    print(valid_data_set.facts[0])
    print(valid_data_set.facts_valid_lens[0])
    valid_data_iter = DataLoader(valid_data_set,50)
    encoder=TransformerEncoderCnn(len(vocab),128,128,128,128,128,8,[128],128,256,128,4,0.2)

    net = EncoderCnn2(encoder, 128, [4, 8, 16, 32, 64, 128, 256], [62, 62, 62, 62, 62, 62, 62])
    checkpoint = torch.load('./checkpoint/net_trans_gru7_0.692.pth')
    # checkpoint = torch.load('./checkpoint/net_trans_AFF.pth')


    net.load_state_dict(checkpoint)
    net.to(try_gpu())
    precision, recall, f1, accurcay = valid_Macro(net, valid_data_iter, try_gpu())
    # print(f'测试集：accurcay={accurcay:.3f},precision={precision:.3f},recall={recall:.3f},f1={f1:.3f}')



    # valid_Macro2(net, valid_data_iter, try_gpu())