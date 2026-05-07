# src/embeddings.py
# 词向量加载
from gensim.models import Word2Vec
import torch

def train_word2vec(corpus_path, dim=128, save_prefix="word2vec"):
    """
    训练词向量（只需运行一次）
    """
    from gensim.models.word2vec import LineSentence
    model = Word2Vec(LineSentence(corpus_path),
                     vector_size=dim, window=8, min_count=3, sg=1, epochs=20)
    model.save(f"{save_prefix}_{dim}.model")
    model.wv.save_word2vec_format(f"{save_prefix}_{dim}.vec")
    print("✅ Word2Vec model trained and saved.")

def load_embeddings(model_path):
    """
    加载词向量并构建词表
    """
    w2v = Word2Vec.load(model_path)
    vocab = {word: i for i, word in enumerate(w2v.wv.index_to_key)}
    vocab.update({"<unk>": len(vocab), "<pad>": len(vocab) + 1})
    emb_matrix = torch.randn(len(vocab), w2v.vector_size)
    for word, idx in vocab.items():
        if word in w2v.wv:
            emb_matrix[idx] = torch.tensor(w2v.wv[word])
    return vocab, emb_matrix
