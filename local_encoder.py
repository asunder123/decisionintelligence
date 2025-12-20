import torch
import torch.nn as nn
import os
from collections import Counter

MODEL_PATH = "models/local_encoder.pt"
VOCAB_PATH = "models/vocab.pt"

# -------------------------------
# TOKENIZER
# -------------------------------
def build_vocab(texts, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(t.lower().split())

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab


def tokenize(text, vocab, max_len=64):
    tokens = text.lower().split()
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens][:max_len]
    return ids + [0] * (max_len - len(ids))


# -------------------------------
# LOCAL TRANSFORMER ENCODER
# -------------------------------
class LocalEncoder(nn.Module):
    def __init__(self, vocab_size, dim=128, layers=2, heads=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=layers
        )

    def forward(self, x):
        x = self.embed(x)
        x = self.encoder(x)
        return x.mean(dim=1)  # sentence embedding


# -------------------------------
# LOAD / SAVE
# -------------------------------
def save_encoder(model, vocab):
    torch.save(model.state_dict(), MODEL_PATH)
    torch.save(vocab, VOCAB_PATH)


def load_encoder():
    if os.path.exists(MODEL_PATH) and os.path.exists(VOCAB_PATH):
        vocab = torch.load(VOCAB_PATH)
        model = LocalEncoder(len(vocab))
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()
        return model, vocab
    return None, None


# -------------------------------
# INCREMENTAL TRAINING
# -------------------------------
def train_incremental(texts, epochs=3):
    model, vocab = load_encoder()

    if vocab is None:
        vocab = build_vocab(texts)
        model = LocalEncoder(len(vocab))

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()

    tokenized = [
        tokenize(t, vocab) for t in texts
    ]

    data = torch.tensor(tokenized)

    for _ in range(epochs):
        for i in range(len(data) - 1):
            e1 = model(data[i].unsqueeze(0))
            e2 = model(data[i + 1].unsqueeze(0))
            loss = loss_fn(e1, e2)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    save_encoder(model, vocab)
    return model, vocab


def encode_texts(texts):
    model, vocab = load_encoder()
    tokenized = [
        tokenize(t, vocab) for t in texts
    ]
    data = torch.tensor(tokenized)
    with torch.no_grad():
        return model(data).numpy()
