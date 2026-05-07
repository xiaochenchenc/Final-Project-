# train_mtl.py
# 训练入口
import torch
from torch.utils.data import DataLoader
from src.embeddings import load_embeddings
from src.dataset import AccidentDataset
from src.model import AccidentMTL
from src.trainer import train_mtl

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. 加载词向量（使用 Word2Vec 目录下现有模型）
vocab, emb_matrix = load_embeddings("Word2Vec/word2vec_128.model")

# 2. 数据加载（使用 Data/Data_MyType 下的 json）
train_data = AccidentDataset("Data/Data_MyType/train.json", vocab)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# 3. 初始化模型
model = AccidentMTL(
    vocab_size=len(vocab),
    emb_dim=128,
    n_heads=8,
    n_layers=4,
    hidden_dim=256,
    num_causes=62,
    num_levels=3,
    emb_matrix=emb_matrix,
)

# 4. 优化器
opt = torch.optim.Adam(model.parameters(), lr=3e-4)

# 5. 训练
train_mtl(model, train_loader, opt, device, epochs=20)
