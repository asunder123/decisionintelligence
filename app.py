
import streamlit as st
from pathlib import Path
from collections import Counter
import json
import numpy as np
import faiss
import pickle
import pandas as pd
from io import BytesIO
from sklearn.feature_extraction.text import TfidfVectorizer

# ======================================================
# Storage Paths
# ======================================================
DATA_DIR = Path("data_store")
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA_DIR / "staffing_data.json"
INDEX_FILE = DATA_DIR / "vector_index.faiss"
META_FILE = DATA_DIR / "vector_meta.json"
VECTORIZER_FILE = DATA_DIR / "vectorizer.pkl"
CONTEXTS_FILE = DATA_DIR / "contexts.json"

# ======================================================
# Data Persistence
# ======================================================
def load_raw():
    return json.loads(RAW_FILE.read_text(encoding="utf-8")) if RAW_FILE.exists() else []

def save_raw(records):
    RAW_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")

def load_contexts():
    return json.loads(CONTEXTS_FILE.read_text(encoding="utf-8")) if CONTEXTS_FILE.exists() else []

def save_contexts(contexts):
    unique = sorted(set(contexts))
    CONTEXTS_FILE.write_text(json.dumps(unique, indent=2), encoding="utf-8")

# ======================================================
# Index Persistence
# ======================================================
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

# ======================================================
# Helpers
# ======================================================
def read_uploaded_file(uploaded_file) -> pd.DataFrame | None:
    try:
        name = uploaded_file.name.lower()
        bio = BytesIO(uploaded_file.getvalue())
        if name.endswith(".csv"):
            return pd.read_csv(bio)
        elif name.endswith(".xlsx"):
            return pd.concat(pd.read_excel(bio, sheet_name=None, engine="openpyxl").values(), ignore_index=True)
        else:
            st.warning(f"Unsupported file: {uploaded_file.name}")
            return None
    except Exception as e:
        st.error(f"Failed to read {uploaded_file.name}: {e}")
        return None

def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(float)
        else:
            df[c] = df[c].astype(str).fillna("").str.strip()
    return df

def row_to_record(row: pd.Series, context: str) -> dict:
    rec = {"context": context}
    for c, v in row.items():
        rec[c] = None if (isinstance(v, float) and pd.isna(v)) else v
    return rec

def record_to_text(rec: dict) -> str:
    parts = [f"context:{rec.get('context','default')}"]
    for k, v in rec.items():
        if k != "context" and v:
            parts.append(f"{k}:{v}")
    return " ".join(parts)

def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

# ======================================================
# Ingestion & Index Build
# ======================================================
def ingest_files(files, context_by_file):
    all_records = load_raw()
    contexts_seen = load_contexts()
    ingested_count = 0
    bad_files = []

    for f in files:
        df = read_uploaded_file(f)
        if df is None or df.empty:
            bad_files.append(f.name)
            continue
        ctx = (context_by_file.get(f.name) or "").strip() or "default"
        df = normalize_df(df)
        for _, row in df.iterrows():
            rec = row_to_record(row, ctx)
            all_records.append(rec)
            contexts_seen.append(ctx)
            ingested_count += 1

    if bad_files:
        st.error(f"Skipped files: {', '.join(bad_files)}")

    if ingested_count == 0:
        st.error("No rows ingested. Check file types/content.")
        st.stop()

    save_raw(all_records)
    save_contexts(contexts_seen)

    texts = [record_to_text(r) for r in all_records]
    if not texts:
        st.error("No valid text to build index.")
        st.stop()

    vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts).toarray().astype("float32")
    tfidf_norm = l2_normalize(tfidf)
    index = faiss.IndexFlatIP(tfidf_norm.shape[1])
    index.add(tfidf_norm)
    save_index(index, all_records, vectorizer)

    return ingested_count

# ======================================================
# Semantic Search
# ======================================================
def semantic_search(query, top_k=None, selected_contexts=None, min_similarity=0.25):
    index, meta, vectorizer = load_index()
    if not index or not vectorizer:
        return [], "Index not built yet."

    q_vec = vectorizer.transform([query]).toarray().astype("float32")
    q_vec /= (np.linalg.norm(q_vec) + 1e-12)
    window = len(meta) if top_k is None else min(max(top_k * 5, 50), len(meta))
    sims, ids = index.search(q_vec, window)

    wanted = set(selected_contexts or [])
    results = []
    for i, idx in enumerate(ids[0]):
        if idx >= len(meta):
            continue
        rec = meta[idx]
        ctx = rec.get("context", "default")
        if wanted and ctx not in wanted:
            continue
        sim = float(sims[0][i])
        if sim >= min_similarity:
            results.append({"record": rec, "context": ctx, "similarity": sim})
            if top_k and len(results) >= top_k:
                break

    return sorted(results, key=lambda r: r["similarity"], reverse=True), ""
# ======================================================
# UI
# ======================================================
st.set_page_config(layout="wide")
st.title("Staffing Intelligence — Modularized & Safe")
st.caption("Upload → Ingest → Index → Query with semantic similarity")

# Ingest Section
st.subheader("1️⃣ Ingest Staffing Data")
files = st.file_uploader("Upload CSV/XLSX", accept_multiple_files=True)
context_by_file = {}
if files:
    for f in files:
        default_ctx = Path(f.name).stem.replace(" ", "_")
        context_by_file[f.name] = st.text_input(f"Context for {f.name}", value=default_ctx)

if files and st.button("Ingest & Build Index"):
    count = ingest_files(files, context_by_file)
    st.success(f"Ingested {count} rows. Index rebuilt.")

# Context Inventory
data = load_raw()
st.subheader("📚 Context Inventory")
if data:
    counts = Counter([r.get("context", "default") for r in data])
    st.write(counts)
else:
    st.info("No data yet.")

# Query Section
st.subheader("2️⃣ Ask a Staffing Question")
query = st.text_input("Example: Do we have enough backend engineers for APAC Cloud next quarter?")
persisted_contexts = load_contexts()
selected_contexts = st.multiselect("Filter by context", options=sorted(set(persisted_contexts)))
show_all = st.checkbox("Show all matches", value=True)
min_similarity = st.slider("Minimum similarity", 0.0, 1.0, 0.25, 0.01)
top_k = None if show_all else st.slider("Top-K", 1, 200, 10)

if query:
    results, note = semantic_search(query, top_k=top_k, selected_contexts=selected_contexts, min_similarity=min_similarity)
    if note:
        st.warning(note)
    elif results:
        st.write(f"Found {len(results)} matches (threshold ≥ {min_similarity:.2f})")
        for r in results:
            st.write(f"Sim: {r['similarity']:.4f} → {r['record']}")
    else:
        st.error("No results meet the similarity")
