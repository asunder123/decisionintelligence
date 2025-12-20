import faiss
import pickle
import os
import numpy as np

VECTOR_PATH = "data/vectors.faiss"
META_PATH = "data/metadata.pkl"
DIM = 128

def load_store():
    if os.path.exists(VECTOR_PATH):
        index = faiss.read_index(VECTOR_PATH)
        meta = pickle.load(open(META_PATH, "rb"))
    else:
        index = faiss.IndexFlatL2(DIM)
        meta = []
    return index, meta


def save_store(index, meta):
    os.makedirs("data", exist_ok=True)
    faiss.write_index(index, VECTOR_PATH)
    pickle.dump(meta, open(META_PATH, "wb"))


def add_records(vectors, records):
    index, meta = load_store()
    index.add(np.array(vectors).astype("float32"))
    meta.extend(records)
    save_store(index, meta)
