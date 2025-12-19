
import faiss
import pickle
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path

DATA_DIR = Path("data_store")
INDEX_FILE = DATA_DIR / "vector_index.faiss"
META_FILE = DATA_DIR / "vector_meta.json"
VECTORIZER_FILE = DATA_DIR / "vectorizer.pkl"

def save_index(index, meta, vectorizer):
    faiss.write_index(index, str(INDEX_FILE))
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with open(VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

def load_index():
    if INDEX_FILE.exists() and META_FILE.exists() and VECTORIZER_FILE.exists():
        index = faiss.read_index(str(INDEX_FILE))
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        with open(VECTORIZER_FILE, "rb") as f:
            vectorizer = pickle.load(f)
        return index, meta, vectorizer
    return None, [], None

def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def build_index(records):
    texts = [record_to_text(r) for r in records]
    vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts).toarray().astype("float32")
    tfidf_norm = l2_normalize(tfidf)
    index = faiss.IndexFlatIP(tfidf_norm.shape[1])
    index.add(tfidf_norm)
    return index, vectorizer

def record_to_text(rec: dict) -> str:
    parts = [f"context:{rec.get('context','default')}"]
    for k, v in rec.items():
      if k != "context" and v:
       parts.append(f"{k}:{v}")
    return parts
 
