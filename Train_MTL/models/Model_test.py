from .DataSet import *
from .EncoderDecoder import *
from .utils_cnn import *
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score,classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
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
    return precision,recall,f1,accurcay

if __name__ == '__main__':
    valid_path = "Data/Data_MyType/test.json"
    emb_pat = "Word2Vec/word2vec_128.model"
    seed_everything()
    vocab = EmbGensim(emb_pat)
    valid_data_set = RailDataset(valid_path, 256, vocab)
    valid_data_iter = DataLoader(valid_data_set,50)
    encoder=TransformerEncoder(len(vocab),128,128,128,128,128,8,[128],128,256,128,4,0.1)
    net = Encoder(encoder, 256, 128, 62)



    checkpoint = torch.load('models/checkpoint/net_trans_0.6737.pth')


    net.load_state_dict(checkpoint)
    net.to(try_gpu())
    precision, recall, f1, accurcay = valid_Macro(net, valid_data_iter, try_gpu())
    print(f'测试集：accurcay={accurcay:.3f},precision={precision:.3f},recall={recall:.3f},f1={f1:.3f}')