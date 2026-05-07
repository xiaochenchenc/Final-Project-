from .DataSet import *
from .EncoderDecoder import *
from .utils import *
from torch.utils.data import DataLoader
path="Data/Data_MyType/train.json"
valid_path="Data/Data_MyType/valid.json"
emb_pat="Word2Vec/word2vec_128.model"
# 传统的transformer
seed_everything()
vocab=EmbGensim(emb_pat)

train_data_set=RailDataset(path,256,vocab)
valid_data_set=RailDataset(valid_path,256,vocab)
train_data_iter=DataLoader(train_data_set,200,shuffle=True)
valid_data_iter=DataLoader(valid_data_set,200)

embeds=vocab.getVectors()

encoder=TransformerEncoder(len(vocab),128,128,128,128,128,8,[128],128,256,128,4,0.1)
encoder.embedding.weight.data.copy_(embeds)
net=Encoder(encoder,256,128,62)

print(net)
print(sum([param.nelement() for param in net.parameters()]))
Train_Model(net,train_data_iter,valid_data_iter,0.0006,50,try_gpu())

