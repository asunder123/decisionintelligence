
# app.py
import streamlit as st
import pandas as pd
from collections import defaultdict, Counter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

from vector_store import load_store, add_records
from local_encoder import train_incremental, encode_texts

from PyPDF2 import PdfReader
from docx import Document

from pyvis.network import Network
import networkx as nx
import tempfile
import streamlit.components.v1 as components
import re
import math

# ==================================================
# PAGE SETUP
# ==================================================
st.set_page_config(layout="wide")
st.title("🧠 Unified Decision Intelligence Platform")

st.markdown("""
**Closed Decision Loop**
1. Upload & ingest data  
2. Train local encoder  
3. Update vector DB  
4. Auto-select **optimal** cluster (rich insights & efficacy)  
5. Derive anchors **only** from the optimal cluster  
6. **Unified topology** (anchor → value → record) with drilldown  
7. Scoped clustering & predictive signal ranking  
8. Top-3 actions & tiered drilldowns  
9. **Cluster learning cards** explaining what was learned from patterns  
""")

# -------------------------
# Helpers
# -------------------------
def safe_str(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return " ".join(str(x).split())

def parse_keyvals(line: str):
    """
    Parse anchor-like pairs from a record text.
    Accepts: "A: x | B: y" or "A=x" and a heuristic "Owner John Doe".
    Returns list[(key, value)].
    """
    out = []
    if not isinstance(line, str) or not line.strip():
        return out
    for part in re.split(r"\s*\|\s*", line):
        s = part.strip()
        if not s:
            continue
        if ":" in s:
            k, v = s.split(":", 1)
        elif "=" in s:
            k, v = s.split("=", 1)
        else:
            m = re.match(r"^([A-Za-z][A-Za-z0-9_ ./-]{2,})\s+(.+)$", s)
            if m:
                k, v = m.group(1), m.group(2)
            else:
                continue
        k, v = safe_str(k).strip(), safe_str(v).strip()
        if k and v:
            out.append((k, v))
    return out

def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    H = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            H -= p * math.log(p + 1e-12)
    return H

def normalized_entropy(counts: Counter) -> float:
    K = len(counts)
    if K <= 1:
        return 0.0
    H = shannon_entropy(counts)
    return min(1.0, H / math.log(K + 1e-12))

def cosine_sim_matrix(vecs: np.ndarray) -> np.ndarray:
    """
    Cosine similarity on vectors; L2-normalize defensively.
    """
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    unit = vecs / norms
    return np.clip(unit @ unit.T, -1, 1)

def anchor_value_stats(records: list[dict]):
    """
    Returns:
      - av_counts: dict[anchor] -> Counter(value -> count)
      - coverage: Counter(anchor -> #records that contain anchor at least once)
    """
    av_counts = defaultdict(Counter)
    coverage = Counter()
    for r in records:
        seen = set()
        for k, v in parse_keyvals(r["text"]):
            av_counts[k][v] += 1
            seen.add(k)
        for k in seen:
            coverage[k] += 1
    return av_counts, coverage

def normalized_entropy_from_counter(c: Counter) -> float:
    return normalized_entropy(c)

def tfidf_top_terms(in_texts: list[str], out_texts: list[str], top_n: int = 12):
    """
    Contrastive TF-IDF: train on in+out; take feature weights averaged for 'in' docs.
    """
    if not in_texts:
        return []
    corpus = in_texts + out_texts
    try:
        vect = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )
    except Exception:
        vect = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X = vect.fit_transform(corpus)
    feats = np.array(vect.get_feature_names_out())
    in_mat = X[:len(in_texts)]
    weights = np.asarray(in_mat.mean(axis=0)).ravel()
    top_idx = weights.argsort()[::-1][:top_n]
    return [(feats[i], float(weights[i])) for i in top_idx if weights[i] > 0]

def cosine_sim_matrix_l2(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    U = vecs / norms
    return np.clip(U @ U.T, -1, 1)

def cluster_prototype_and_outliers(cluster_vecs: np.ndarray, k_outliers: int = 3):
    """
    Prototype = argmax cosine to centroid; Outliers = k smallest cosine to centroid.
    Returns (proto_idx, outlier_indices(list), similarities(np.ndarray))
    """
    if len(cluster_vecs) == 0:
        return None, [], np.array([])
    centroid = np.mean(cluster_vecs, axis=0, keepdims=True)
    sims = cosine_sim_matrix_l2(np.vstack([centroid, cluster_vecs]))[0, 1:]
    proto = int(np.argmax(sims)) if len(sims) else None
    k = min(k_outliers, len(sims))
    outliers = list(np.argsort(sims)[:k]) if k > 0 else []
    return proto, outliers, sims

# ==================================================
# UPLOAD & INGESTION
# ==================================================
st.header("📥 Upload & Update System")

uploaded_files = st.file_uploader(
    "Upload Excel / PDF / DOCX / TXT",
    accept_multiple_files=True
)

if st.button("🚀 Ingest & Update") and uploaded_files:
    records, texts = [], []

    for f in uploaded_files:
        name = f.name or ""
        lower = name.lower()

        # ---------- EXCEL ----------
        if lower.endswith(".xlsx") or lower.endswith(".xls"):
            try:
                df = pd.read_excel(f)
            except Exception:
                df = pd.read_excel(f, engine="openpyxl")

            for _, r in df.iterrows():
                parts = []
                for c in df.columns:
                    val = r[c]
                    if pd.notna(val):
                        parts.append(f"{safe_str(c)}: {safe_str(val)}")
                t = " | ".join(parts)
                if t.strip():
                    rec = {"text": t, "source_file": name, "type": "excel"}
                    records.append(rec); texts.append(t)

        # ---------- PDF ----------
        elif lower.endswith(".pdf"):
            try:
                reader = PdfReader(f)
                for p in reader.pages:
                    tx = p.extract_text()
                    if tx and tx.strip():
                        rec = {"text": safe_str(tx), "source_file": name, "type": "document"}
                        records.append(rec); texts.append(rec["text"])
            except Exception as e:
                st.warning(f"PDF read failed for {name}: {e}")

        # ---------- DOCX ----------
        elif lower.endswith(".docx"):
            try:
                doc = Document(f)
                for p in doc.paragraphs:
                    t = safe_str(p.text)
                    if t:
                        rec = {"text": t, "source_file": name, "type": "document"}
                        records.append(rec); texts.append(t)
            except Exception as e:
                st.warning(f"DOCX read failed for {name}: {e}")

        # ---------- TXT ----------
        else:
            try:
                raw = f.read()
                if hasattr(f, "seek"): f.seek(0)
                content = raw.decode("utf-8", errors="ignore")
            except Exception:
                content = ""
            for block in content.split("\n\n"):
                t = safe_str(block)
                if t:
                    rec = {"text": t, "source_file": name, "type": "document"}
                    records.append(rec); texts.append(t)

    # Train encoder on new texts, embed, and update store
    if texts:
        train_incremental(texts)
        vectors = encode_texts(texts)
        add_records(vectors, records)
        st.success(f"System updated with {len(records)} new records.")
    else:
        st.info("No valid content found in uploaded files.")

# ==================================================
# LOAD VECTOR DB
# ==================================================
_, meta = load_store()
if not meta:
    st.info("Vector DB is empty. Please ingest data first.")
    st.stop()

all_texts = [m["text"] for m in meta]
all_vecs = encode_texts(all_texts)
S_all = cosine_sim_matrix(all_vecs)

# ==================================================
# GLOBAL CLUSTERING: auto-select k and cluster all records
# ==================================================
st.header("🧭 Optimal Cluster Discovery (global)")

def auto_select_k(vecs: np.ndarray, k_min=2, k_max=12) -> int:
    n = len(vecs)
    if n <= k_min:
        return max(1, n)
    best_k = None
    best_score = -1
    upper = min(k_max, max(k_min, n-1))
    for k in range(k_min, upper+1):
        try:
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(vecs)
            # silhouette with euclidean on L2-normalized vectors approximates cosine
            score = silhouette_score(vecs, labels, metric="euclidean")
            if score > best_score:
                best_score = score
                best_k = k
        except Exception:
            continue
    return best_k or min(6, max(2, n))

use_auto_k = st.checkbox("Auto-select global k (silhouette)", value=True)
if use_auto_k:
    global_k = auto_select_k(all_vecs)
    st.caption(f"Auto-selected global k = {global_k}")
else:
    global_k = st.slider(
        "Number of global clusters (k)",
        min_value=2, max_value=min(20, len(all_vecs)),
        value=min(6, len(all_vecs))
    )

if len(all_vecs) <= 2:
    global_labels = np.arange(len(all_vecs))
    global_k = len(set(global_labels))
else:
    global_labels = KMeans(n_clusters=global_k, n_init=10, random_state=42).fit_predict(all_vecs)

clusters_all = defaultdict(list)          # cid -> list of meta dicts
clusters_all_idx = defaultdict(list)      # cid -> list of original indices
for idx, lbl in enumerate(global_labels):
    clusters_all[lbl].append(meta[idx])
    clusters_all_idx[lbl].append(idx)

st.caption(f"Global clusters formed: {len(clusters_all)}")

# ==================================================
# CLUSTER EFFICACY SCORING
# ==================================================
def cluster_metrics(cid: int, rec_idxs: list[int]) -> dict:
    size = len(rec_idxs)
    if size == 0:
        return {
            "cluster_id": cid, "size": 0,
            "best_anchor": "(none)", "best_value": "(none)",
            "best_dominance": 0.0, "coverage": 0.0,
            "purity": 0.0, "cohesion": 0.0, "separation": 0.0,
            "effect_size": 0.0, "efficacy_score": 0.0
        }

    # Anchor/value counts
    anchor_value_counts = defaultdict(Counter)
    anchor_coverage = Counter()
    for idx in rec_idxs:
        seen_anchors = set()
        for k, v in parse_keyvals(meta[idx]["text"]):
            anchor_value_counts[k][v] += 1
            seen_anchors.add(k)
        for a in seen_anchors:
            anchor_coverage[a] += 1

    best_anchor, best_value, best_dom, best_cov, best_counts = "(none)", "(none)", 0.0, 0.0, Counter()
    for a, ctr in anchor_value_counts.items():
        if not ctr:
            continue
        top_val, top_cnt = ctr.most_common(1)[0]
        dom = top_cnt / size
        cov = (anchor_coverage[a] / size) if size else 0.0
        if dom > best_dom:
            best_anchor, best_value, best_dom, best_cov, best_counts = a, top_val, dom, cov, ctr

    purity = 1.0 - normalized_entropy(best_counts)

    # Cohesion & separation
    sub = S_all[np.ix_(rec_idxs, rec_idxs)]
    cohesion = float(np.mean(sub)) if size >= 2 else 0.0
    others = [i for i in range(len(meta)) if i not in rec_idxs]
    separation = float(np.mean(S_all[np.ix_(rec_idxs, others)])) if (size >= 1 and len(others) >= 1) else 0.0
    effect_size = cohesion - separation

    # Efficacy weights
    w_dom = st.session_state.get("w_dom", 0.35)
    w_cov = st.session_state.get("w_cov", 0.15)
    w_eff = st.session_state.get("w_eff", 0.25)
    w_pur = st.session_state.get("w_pur", 0.15)
    w_siz = st.session_state.get("w_siz", 0.10)
    size_term = min(size / 10, 1.0)
    efficacy = (
        w_dom * best_dom +
        w_cov * best_cov +
        w_eff * effect_size +
        w_pur * purity +
        w_siz * size_term
    )

    return {
        "cluster_id": cid,
        "size": size,
        "best_anchor": best_anchor,
        "best_value": best_value,
        "best_dominance": round(best_dom, 3),
        "coverage": round(best_cov, 3),
        "purity": round(purity, 3),
        "cohesion": round(cohesion, 3),
        "separation": round(separation, 3),
        "effect_size": round(effect_size, 3),
        "efficacy_score": round(efficacy, 3)
    }

with st.expander("⚖️ Efficacy weights (advanced)", expanded=False):
    w_dom = st.slider("Weight: Dominance", 0.0, 1.0, 0.35, 0.01)
    w_cov = st.slider("Weight: Coverage", 0.0, 1.0, 0.15, 0.01)
    w_eff = st.slider("Weight: Effect Size (cohesion - separation)", 0.0, 1.0, 0.25, 0.01)
    w_pur = st.slider("Weight: Purity (1 - entropy)", 0.0, 1.0, 0.15, 0.01)
    w_siz = st.slider("Weight: Size scaling", 0.0, 1.0, 0.10, 0.01)
    total = w_dom + w_cov + w_eff + w_pur + w_siz
    if abs(total - 1.0) > 1e-6:
        st.warning(f"Weights sum is {total:.2f}; they should sum to 1.0. Values will be normalized.")
        w_dom, w_cov, w_eff, w_pur, w_siz = [w / total for w in [w_dom, w_cov, w_eff, w_pur, w_siz]]
    st.session_state["w_dom"] = w_dom
    st.session_state["w_cov"] = w_cov
    st.session_state["w_eff"] = w_eff
    st.session_state["w_pur"] = w_pur
    st.session_state["w_siz"] = w_siz

rows = []
for cid, rec_idxs in clusters_all_idx.items():
    rows.append(cluster_metrics(cid, rec_idxs))
df_metrics = pd.DataFrame(rows).sort_values(
    ["efficacy_score", "best_dominance", "effect_size", "size"], ascending=[False, False, False, False]
)
with st.expander("📊 Cluster metrics (global)", expanded=True):
    st.dataframe(df_metrics, use_container_width=True)

best_row = df_metrics.iloc[0]
best_cid = int(best_row["cluster_id"])
st.success(
    f"✅ Selected **optimal cluster {best_cid}** | size={best_row['size']} | "
    f"efficacy={best_row['efficacy_score']} | anchor={best_row['best_anchor']}→{best_row['best_value']} | "
    f"dom={best_row['best_dominance']} | cov={best_row['coverage']} | purity={best_row['purity']} | "
    f"effect={best_row['effect_size']}"
)

# Optimal cluster subset
opt_indices = clusters_all_idx[best_cid]
opt_meta = [meta[i] for i in opt_indices]
opt_texts = [m["text"] for m in opt_meta]
st.write(f"**Optimal-cluster records:** {len(opt_meta)} (out of {len(meta)})")

# ==================================================
# ANCHOR DISCOVERY (restricted to optimal cluster)
# ==================================================
st.header("🔎 Anchors derived from the optimal cluster")

anchor_index = defaultdict(lambda: defaultdict(list))  # anchor -> value -> list of indices (within opt_meta)
for i, t in enumerate(opt_texts):
    for k, v in parse_keyvals(t):
        anchor_index[k][v].append(i)

if not anchor_index:
    st.info("No anchors discovered in the optimal cluster (expected patterns like 'Key: Value').")
    st.stop()

anchor_list = sorted(anchor_index.keys())
default_anchor = best_row["best_anchor"] if best_row["best_anchor"] in anchor_list else anchor_list[0]

selected_anchors = st.multiselect(
    "Select anchor(s) (fields)",
    options=anchor_list,
    default=[default_anchor]
)

require_all = st.checkbox(
    "Require all selected anchors (AND)",
    value=False,
    help="Checked = record must have **all** selected anchors. Unchecked = **any** selected anchor."
)

if not selected_anchors:
    st.info("Select at least one anchor to proceed.")
    st.stop()

# Optional per-anchor value filters (on optimal cluster)
with st.expander("Filter by specific values (optional)"):
    selected_values_map = {}
    for a in selected_anchors:
        value_counts = {v: len(ids) for v, ids in anchor_index[a].items()}
        sorted_values = sorted(value_counts.items(), key=lambda x: x[1], reverse=True)
        top_values = [v for v, _ in sorted_values[:50]]
        selected_values_map[a] = st.multiselect(
            f"Values for '{a}' (top {len(top_values)})",
            options=top_values,
            default=top_values[: min(5, len(top_values))] if len(selected_anchors) == 1 else []
        )

# Compute subset indices across anchors + values
per_anchor_sets = []
for a in selected_anchors:
    chosen_vals = selected_values_map.get(a) or []
    if chosen_vals:
        idxs = set()
        for v in chosen_vals:
            idxs.update(anchor_index[a].get(v, []))
        per_anchor_sets.append(idxs)
    else:
        all_idxs = set()
        for v, ids in anchor_index[a].items():
            all_idxs.update(ids)
        per_anchor_sets.append(all_idxs)

subset_idx = sorted(set.intersection(*per_anchor_sets)) if require_all and per_anchor_sets else sorted(set().union(*per_anchor_sets))
if not subset_idx:
    st.info("No records in the optimal cluster match the current anchor/value filters.")
    st.stop()

subset_meta = [opt_meta[i] for i in subset_idx]
subset_texts = [m["text"] for m in subset_meta]
st.write(f"**Scoped (optimal→anchors) records:** {len(subset_texts)}")

# ==================================================
# 🌐 UNIFIED TOPOLOGY (anchor → value → record)
# ==================================================
st.header("🌐 Unified Topology Map (anchorable + drilldown)")

# --- Unified topology controls ---
col_a, col_b, col_c = st.columns(3)
with col_a:
    show_records = st.checkbox("Show record nodes (drilldown)", value=True)
with col_b:
    add_sim_edges = st.checkbox("Add record similarity edges", value=False)
with col_c:
    max_records = st.slider("Max record nodes", 20, 500, min(120, len(subset_meta)), 10)

sim_threshold = 0.35
if add_sim_edges:
    sim_threshold = st.slider("Cosine threshold", 0.05, 0.95, 0.35, 0.01)

def render_unified_topology(selected_anchors, idxs, meta_source, show_records=True,
                            add_sim_edges=False, sim_threshold=0.35, max_records=120):
    # Precompute anchor->value counts for edge weights and build value routing
    av_counts = Counter()  # ((anchor, value)) -> count within idxs
    for i in idxs:
        for k, v in parse_keyvals(meta_source[i]["text"]):
            if k in selected_anchors:
                av_counts[(k, v)] += 1

    # Build graph
    G = nx.DiGraph()

    # Root node for a single unified map
    root_id = "ROOT::ANCHORS"
    G.add_node(root_id, label="Anchors", color="#0d6efd", size=30)
    G.nodes[root_id]["level"] = 0

    # Anchor nodes
    for a in selected_anchors:
        a_id = f"A::{a}"
        G.add_node(a_id, label=a, color="#1f78b4", size=26)
        G.nodes[a_id]["level"] = 1
        G.add_edge(root_id, a_id)

    # Value nodes (one per (anchor,value)) + edges Anchor→Value with width by counts
    value_node_ids = {}  # (a,v) -> node_id
    for (a, v), cnt in av_counts.items():
        v_id = f"V::{a}::{v}"
        if v_id not in value_node_ids:
            value_node_ids[(a, v)] = v_id
            G.add_node(v_id, label=v, color="#17becf", size=20)
            G.nodes[v_id]["level"] = 2
            G.add_edge(f"A::{a}", v_id, title=f"{cnt}", width=max(1, min(8, int(cnt))))

    # Record nodes + edges Value→Record (drilldown)
    show_idxs = idxs[:max_records] if show_records else []
    record_node_ids = []
    for i in show_idxs:
        preview = meta_source[i]["text"]
        preview = (preview[:220] + "...") if len(preview) > 220 else preview
        r_id = f"R::{i}"
        record_node_ids.append(r_id)
        G.add_node(r_id, label=preview, color="#636363", size=12)
        G.nodes[r_id]["level"] = 3
        # connect record to each value it has for selected anchors
        for k, v in parse_keyvals(meta_source[i]["text"]):
            if k in selected_anchors:
                v_id = value_node_ids.get((k, v))
                if v_id:
                    G.add_edge(v_id, r_id)

    # Optional similarity edges among record nodes
    if add_sim_edges and len(show_idxs) >= 2:
        texts_local = [meta_source[i]["text"] for i in show_idxs]
        vecs_local = encode_texts(texts_local)
        S_local = cosine_sim_matrix(vecs_local)
        N = len(show_idxs)
        # cap extra edges for readability
        max_extra_edges = st.slider("Max similarity edges", 10, 500, 120, 10)
        added = 0
        for a in range(N):
            for b in range(a + 1, N):
                if S_local[a, b] >= sim_threshold:
                    G.add_edge(f"R::{show_idxs[a]}", f"R::{show_idxs[b]}", title=f"{S_local[a,b]:.2f}", color="#cccccc")
                    added += 1
                    if added >= max_extra_edges:
                        break
            if added >= max_extra_edges:
                break

    # Render with PyVis in hierarchical mode (ROOT -> Anchor -> Value -> Record)
    net = Network(height="620px", width="100%", directed=True, bgcolor="#ffffff")
    net.from_nx(G)
    net.set_options("""
    {
      "nodes": {"shape":"dot","size":14},
      "edges": {"arrows": {"to": {"enabled": true}}, "smooth": false},
      "layout": {"hierarchical": true},
      "physics": {
        "enabled": false,
        "hierarchicalRepulsion": {"nodeDistance": 140}
      }
    }
    """)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        components.html(open(f.name, "r", encoding="utf-8").read(), height=660)

render_unified_topology(
    selected_anchors=selected_anchors,
    idxs=subset_idx,
    meta_source=opt_meta,
    show_records=show_records,
    add_sim_edges=add_sim_edges,
    sim_threshold=sim_threshold,
    max_records=max_records
)

# ==================================================
# 🧩 ML CLUSTERING (SCOPED TO OPTIMAL→ANCHOR SELECTION)
# ==================================================
st.header("🧩 ML Clustering scoped to optimal-cluster anchor/value(s)")

subset_vecs = encode_texts(subset_texts)

# Choose k based on subset size
if len(subset_vecs) == 1:
    labels = [0]; k = 1
elif len(subset_vecs) == 2:
    labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(subset_vecs); k = 2
else:
    k_default = 3
    k = st.slider("Number of clusters (k)", min_value=2, max_value=min(10, len(subset_vecs)), value=min(k_default, len(subset_vecs)))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(subset_vecs)

clusters = defaultdict(list)
for lbl, rec in zip(labels, subset_meta):
    clusters[lbl].append(rec)

st.write({f"Cluster {c}": len(rs) for c, rs in clusters.items()})

# ==================================================
# 🔎 What each cluster learned from the patterns (learning cards)
# ==================================================
st.header("🔎 What each cluster learned from the patterns")

# Precompute: texts and vectors aligned to subset_meta order
subset_texts_aligned = [m["text"] for m in subset_meta]
subset_vecs_aligned = encode_texts(subset_texts_aligned)

# Build quick lookups of cluster membership indices over the scoped subset
cluster_members = {cid: [i for i, lab in enumerate(labels) if lab == cid] for cid in clusters.keys()}

# Global (scoped) anchors baseline for lift
global_av_counts, global_cov = anchor_value_stats(subset_meta)
global_size = len(subset_meta)
eps = 1e-9

for cid in sorted(clusters.keys()):
    member_idxs = cluster_members[cid]
    recs_in = [subset_meta[i] for i in member_idxs]
    recs_out = [subset_meta[i] for i in range(len(subset_meta)) if i not in member_idxs]
    texts_in = [r["text"] for r in recs_in]
    texts_out = [r["text"] for r in recs_out]

    size = len(recs_in)
    if size == 0:
        continue

    # Anchor/value stats in-cluster
    av_in, cov_in = anchor_value_stats(recs_in)

    # Identify best anchor by dominance
    best_anchor, best_value, best_dom, best_cov, best_entropy = "(none)", "(none)", 0.0, 0.0, 0.0
    for a, ctr in av_in.items():
        if not ctr:
            continue
        top_val, top_cnt = ctr.most_common(1)[0]
        dom = top_cnt / size
        cov = cov_in[a] / size
        ent = normalized_entropy_from_counter(ctr)
        if dom > best_dom:
            best_anchor, best_value, best_dom, best_cov, best_entropy = a, top_val, dom, cov, ent

    # Contrastive TF-IDF terms
    top_terms = tfidf_top_terms(texts_in, texts_out, top_n=12)

    # Prototype and outliers by centroid similarity
    c_vecs = subset_vecs_aligned[member_idxs, :]
    proto_local_idx, outlier_local_idxs, sims = cluster_prototype_and_outliers(c_vecs, k_outliers=3)

    # Compute lifts for anchor values vs the rest of scoped data
    lifts = []
    for a, ctr in av_in.items():
        for v, cnt_in in ctr.most_common(15):
            p_in = cnt_in / size
            cnt_global = global_av_counts[a][v]
            cnt_out = max(0, cnt_global - cnt_in)
            size_out = max(1, global_size - size)
            p_out = cnt_out / size_out
            lift = p_in / (p_out + eps)
            lifts.append({"anchor": a, "value": v, "p_in": p_in, "p_out": p_out, "lift": lift})
    lifts_sorted = sorted(lifts, key=lambda x: (x["lift"], x["p_in"]), reverse=True)[:10]

    # Cohesion/separation (within scoped subset)
    if size >= 2:
        S_in = cosine_sim_matrix_l2(c_vecs)
        cohesion = float((np.sum(S_in) - np.trace(S_in)) / max(1, (size*size - size)))  # mean off-diagonal
    else:
        cohesion = 0.0
    if size >= 1 and len(recs_out) >= 1:
        vecs_out = subset_vecs_aligned[[i for i in range(len(subset_meta)) if i not in member_idxs], :]
        sep_mat = (c_vecs / (np.linalg.norm(c_vecs, axis=1, keepdims=True)+1e-9)) @ (vecs_out / (np.linalg.norm(vecs_out, axis=1, keepdims=True)+1e-9)).T
        separation = float(np.mean(sep_mat))
    else:
        separation = 0.0
    effect_size = cohesion - separation

    # UI — Cluster card
    st.markdown(f"### Cluster {cid} — N={size}")
    col1, col2, col3 = st.columns([1,1,1.2])

    with col1:
        st.metric("Primary anchor", best_anchor)
        st.metric("Top value", best_value)
    with col2:
        st.metric("Dominance", f"{best_dom*100:.0f}%")
        st.metric("Coverage", f"{best_cov*100:.0f}%")
    with col3:
        purity = 1.0 - best_entropy
        st.metric("Purity (1 - entropy)", f"{purity:.2f}")
        st.metric("Cohesion - Separation", f"{effect_size:.2f}")

    # Top contrastive anchor-values (lift)
    if lifts_sorted:
        st.caption("**Over-represented anchor→value pairs (by lift):**")
        for x in lifts_sorted:
            st.write(f"- **{x['anchor']} = {x['value']}** — lift {x['lift']:.2f} (in={x['p_in']:.2f}, out={x['p_out']:.2f})")
    else:
        st.caption("No over-represented anchor→value pairs found.")

    # TF-IDF salient terms
    if top_terms:
        st.caption("**Salient terms (contrastive TF‑IDF):**")
        st.write(" • ".join([f"`{t}`" for t, _ in top_terms]))
    else:
        st.caption("No salient terms detected (TF‑IDF).")

    # Prototype & outliers
    with st.expander("📌 Representative & outlier records", expanded=False):
        if proto_local_idx is not None:
            proto_abs_idx = member_idxs[proto_local_idx]
            st.markdown("**Prototype (most representative):**")
            st.write(subset_meta[proto_abs_idx]["text"])
        if outlier_local_idxs:
            st.markdown("**Outliers (least similar to centroid):**")
            for oi in outlier_local_idxs:
                abs_idx = member_idxs[oi]
                txt = subset_meta[abs_idx]["text"]
                st.write("—", txt[:400] + ("..." if len(txt) > 400 else ""))

# ==================================================
# PREDICTIVE SIGNAL & ACTION LOGIC
# ==================================================
def signal_score(dominance, size):
    return round((dominance * 0.7) + (min(size / 10, 1) * 0.3), 2)

def predict_action(anchor, value, dominance, size):
    if dominance >= 0.65 and size >= 6:
        return f"HIRE NEXT for {anchor} = {value}"
    elif dominance >= 0.5:
        return f"ALLOCATE resources to {anchor} = {value}"
    elif dominance >= 0.4:
        return f"REVIEW allocation for {anchor} = {value}"
    else:
        return f"RELEASE / DE-ALLOCATE from {anchor} = {value}"

# ==================================================
# BUILD UNIFIED DECISION POOL (across all selected anchors)
# ==================================================
decision_pool = []

for cid, recs in clusters.items():
    size = len(recs)
    # For each selected anchor, find the strongest (value, dominance) within this cluster
    for a in selected_anchors:
        counter = Counter()
        for r in recs:
            for (k_, v_) in parse_keyvals(r["text"]):
                if k_ == a:
                    counter[(k_.strip(), v_.strip())] += 1

        if not counter:
            continue

        (anchor, value), freq = counter.most_common(1)[0]
        dominance = freq / size

        if dominance < 0.4:
            continue  # Ignore weak signals

        decision_pool.append({
            "cluster_id": cid,
            "anchor": anchor,
            "value": value,
            "dominance": dominance,
            "size": size,
            "score": signal_score(dominance, size),
            "records": recs
        })

decision_pool.sort(key=lambda x: x["score"], reverse=True)
top_decisions = decision_pool[:3]

# ==================================================
# UNIFIED TOP-3 DECISIONS (ACTION-ORIENTED)
# ==================================================
st.header("🧠 Top-3 Unified Decisions (optimal-cluster scope)")

if not top_decisions:
    st.info("No actionable decisions available for the current selection.")
else:
    for i, d in enumerate(top_decisions, 1):
        decision = "ACT" if d["dominance"] >= 0.6 else "REVIEW"
        action = predict_action(d["anchor"], d["value"], d["dominance"], d["size"])

        st.markdown(f"""
### {i}. **{decision}**

**Predicted Action:** 🧭 **{action}**  
**Scope:** {d['anchor']} = {d['value']}  
**Signal Score:** {d['score']}  
**Dominance:** {int(d['dominance']*100)}%  
**Records Involved:** {d['size']}
""")

        with st.expander("📄 In-cluster records driving this decision"):
            for r in d["records"][:10]:
                st.write("•", r["text"])

# ==================================================
# SELECT DECISION TO EXPLAIN
# ==================================================
st.header("🧭 Select Decision to Explain")

if not top_decisions:
    st.stop()

decision_labels = [
    f"{i+1}. {d['anchor']} = {d['value']} "
    f"({'ACT' if d['dominance'] >= 0.6 else 'REVIEW'})"
    for i, d in enumerate(top_decisions)
]

selected_index = st.selectbox(
    "Choose a decision",
    options=list(range(len(top_decisions))),
    format_func=lambda i: decision_labels[i]
)

selected_decision = top_decisions[selected_index]

# ==================================================
# TIERED VIEW: Summary -> Anchor View -> Record Drilldown
# ==================================================
st.header("📚 Tiered Cluster View (optimal-cluster scope)")

# Pick which anchor to analyze in this view
anchor_for_tiers = st.selectbox(
    "Anchor to analyze in this view",
    options=selected_anchors,
    index=0
)

# ---------- Helpers ----------
def render_pyvis_graph(G: nx.Graph, height: int = 520, physics: bool = True, hierarchical: bool = False):
    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor="#ffffff")
    net.from_nx(G)
    layout_cfg = '"hierarchical": true' if hierarchical else '"hierarchical": false'
    physics_cfg = '"enabled": true' if physics else '"enabled": false'
    net.set_options(f"""
    {{
      "nodes": {{"shape":"dot","size":14}},
      "edges": {{"smooth": false, "arrows": {{"to": {{"enabled": true}}}}}},
      "layout": {{ {layout_cfg} }},
      "physics": {{
        {physics_cfg},
        "solver":"forceAtlas2Based",
        "minVelocity":0.75,
        "forceAtlas2Based":{{"gravitationalConstant":-40,"springLength":110}}
      }}
    }}
    """)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        components.html(open(f.name, "r", encoding="utf-8").read(), height=height)

def cluster_stats_for_anchor(clusters_dict, anchor_name: str) -> pd.DataFrame:
    rows = []
    for cid, recs in clusters_dict.items():
        size = len(recs)
        c = Counter()
        for r in recs:
            for k, v in parse_keyvals(r["text"]):
                if k == anchor_name:
                    c[v] += 1
        if c:
            top_value, freq = c.most_common(1)[0]
            dominance = freq / max(1, size)
        else:
            top_value, dominance = "(none)", 0.0
        rows.append({
            "cluster_id": cid,
            "size": size,
            "top_value": top_value,
            "dominance": dominance,
        })
    df = pd.DataFrame(rows).sort_values(["size", "dominance"], ascending=[False, False])
    return df

# ---------- Tier 1: High-level summary ----------
with st.expander("Tier 1 — Cluster Summary (compact)", expanded=True):
    df_summary = cluster_stats_for_anchor(clusters, anchor_for_tiers)
    st.dataframe(df_summary, use_container_width=True)

    # Graph: one node per cluster
    G_summary = nx.DiGraph()
    for _, row in df_summary.iterrows():
        cid = int(row["cluster_id"])
        size = int(row["size"])
        dom = float(row["dominance"])
        topv = str(row["top_value"])
        color = "red" if dom >= 0.6 else ("orange" if dom >= 0.4 else "#7f7f7f")
        label = f"Cluster {cid}\nN={size}\n{anchor_for_tiers}={topv}\nDom={int(100*dom)}%"
        G_summary.add_node(f"C::{cid}", label=label, color=color, size=26)
    render_pyvis_graph(G_summary, height=420, physics=False, hierarchical=True)

# ---------- Tier 2: Anchor → Values → Cluster ----------
with st.expander("Tier 2 — Anchor → Values → Cluster", expanded=True):
    st.caption("Aggregated structure by chosen anchor and values; records are hidden at this tier.")
    G_anchor = nx.DiGraph()
    anchor_node = f"A::{anchor_for_tiers}"
    G_anchor.add_node(anchor_node, label=anchor_for_tiers, color="#1f78b4", size=26)

    value_totals = Counter()
    for cid, recs in clusters.items():
        per_cluster_counts = Counter()
        for r in recs:
            for k, v in parse_keyvals(r["text"]):
                if k == anchor_for_tiers:
                    per_cluster_counts[v] += 1
                    value_totals[v] += 1
        if per_cluster_counts:
            cluster_node = f"C::{cid}"
            dom = df_summary.loc[df_summary["cluster_id"] == cid, "dominance"].values
            dom = float(dom[0]) if len(dom) else 0.0
            color = "red" if dom >= 0.6 else ("orange" if dom >= 0.4 else "#7f7f7f")
            G_anchor.add_node(cluster_node, label=f"Cluster {cid}", color=color, size=22)
            for v, cnt in per_cluster_counts.items():
                v_key = f"V::{v}"
                if v_key not in G_anchor.nodes:
                    G_anchor.add_node(v_key, label=v, color="#17becf", size=20)
                    G_anchor.add_edge(anchor_node, v_key)
                G_anchor.add_edge(v_key, cluster_node, title=f"{cnt}", width=max(1, min(6, int(cnt))))

    render_pyvis_graph(G_anchor, height=520, physics=False, hierarchical=True)

# ---------- Tier 3: Record Drilldown ----------
with st.expander("Tier 3 — Record-level Drilldown", expanded=False):
    cluster_choices = [int(x) for x in df_summary["cluster_id"].tolist()]
    if not cluster_choices:
        st.info("No clusters to drill into.")
    else:
        chosen_cid = st.selectbox("Choose cluster", options=cluster_choices)
        recs = clusters[chosen_cid]

        max_nodes = st.slider("Max records to visualize", 10, 200, min(50, len(recs)))
        show_records = recs[:max_nodes]

        add_sim_edges = st.checkbox("Add record↔record similarity edges (cosine on local encoder)", value=False)
        sim_threshold = 0.35
        if add_sim_edges:
            sim_threshold = st.slider("Cosine threshold", 0.05, 0.95, 0.35, 0.01)

        G_rec = nx.DiGraph()
        value_nodes = {}
        for r in show_records:
            for k, v in parse_keyvals(r["text"]):
                if k == anchor_for_tiers and v:
                    vk = f"V::{v}"
                    if vk not in value_nodes:
                        value_nodes[vk] = v
                        G_rec.add_node(vk, label=v, color="#17becf", size=20)

        for i, r in enumerate(show_records):
            preview = r["text"]
            preview = (preview[:200] + "...") if len(preview) > 200 else preview
            rn = f"R::{i}"
            G_rec.add_node(rn, label=preview, color="#636363", size=12)
            for k, v in parse_keyvals(r["text"]):
                if k == anchor_for_tiers and v:
                    vk = f"V::{v}"
                    if vk in value_nodes:
                        G_rec.add_edge(vk, rn)

        if add_sim_edges and len(show_records) >= 2:
            texts_local = [r["text"] for r in show_records]
            vecs_local = encode_texts(texts_local)
            S_local = cosine_sim_matrix(vecs_local)
            N = len(show_records)
            max_extra_edges = st.slider("Max similarity edges", 10, 500, 120, 10)
            added = 0
            for a in range(N):
                for b in range(a + 1, N):
                    if S_local[a, b] >= sim_threshold:
                        G_rec.add_edge(f"R::{a}", f"R::{b}", title=f"{S_local[a,b]:.2f}", color="#cccccc")
                        added += 1
                        if added >= max_extra_edges:
                            break
                if added >= max_extra_edges:
                    break

        render_pyvis_graph(G_rec, height=560, physics=True, hierarchical=False)
