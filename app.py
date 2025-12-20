
# app.py
import streamlit as st
import pandas as pd
from collections import defaultdict, Counter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from vector_store import load_store, add_records
from local_encoder import train_incremental, encode_texts

from PyPDF2 import PdfReader
from docx import Document

from pyvis.network import Network
import networkx as nx
import tempfile
import streamlit.components.v1 as components

# ---------------- METRICS, UTILS & ACTIONABLE HELPERS ----------------
from datetime import datetime, timedelta
import numpy as np
import re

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
4. Discover ML clusters  
5. Rank predictive signals  
6. Generate Top-3 actions  
7. Visualize actionable topology  
8. Persist decisions & outcomes in the vector DB  
9. Anchor flexibility & human-readable efficacy from actionable columns
""")

# ==================================================
# GENERAL HELPERS
# ==================================================
def now_iso():
    return datetime.utcnow().isoformat()

def safe_len(x):
    try:
        return len(x)
    except Exception:
        return 0

def unify_vectors(vectors_like):
    """
    Ensure we have a 2D numpy array with consistent width.
    Pads/truncates rows to the max length observed.
    """
    if vectors_like is None:
        return np.empty((0, 0))
    # Convert to list of lists
    rows = []
    for v in vectors_like:
        if isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v, dtype=float).flatten()
            rows.append(arr)
        else:
            # Scalar or unknown -> treat as 1D
            rows.append(np.asarray([float(v)], dtype=float))
    if not rows:
        return np.empty((0, 0))
    max_dim = max(r.shape[0] for r in rows)
    norm = []
    for r in rows:
        if r.shape[0] == max_dim:
            norm.append(r)
        elif r.shape[0] < max_dim:
            pad = np.pad(r, (0, max_dim - r.shape[0]), mode="constant")
            norm.append(pad)
        else:
            norm.append(r[:max_dim])
    return np.vstack(norm)

def parse_kv_pairs(text: str):
    """Parse 'A: B | C: D' pattern into dict of lists {A:[B], C:[D]}."""
    kv = defaultdict(list)
    for part in str(text).split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k and v:
                kv[k].append(v)
    return kv

# ==================================================
# DECISION PERSISTENCE
# ==================================================
def render_decision_text(d):
    """Serialize a decision dict into a single text string stored in vector DB."""
    return (
        "DECISION"
        f"|anchor:{d['anchor']}"
        f"|value:{d['value']}"
        f"|dominance:{round(float(d['dominance']), 4)}"
        f"|size:{int(d['size'])}"
        f"|score:{round(float(d['score']), 4)}"
        f"|cohesivity:{int(d['cohesivity_pct'])}"
        f"|chaining:{int(d['chaining_pct'])}"
        f"|cluster_id:{int(d['cluster_id'])}"
        f"|ts:{now_iso()}"
    )

def parse_decision_text(text: str):
    """Deserialize decision text stored in vector DB."""
    if not isinstance(text, str) or not text.startswith("DECISION"):
        return None
    kv = parse_kv_pairs(text)
    try:
        get1 = lambda k: (kv.get(k, [None])[0])
        to_float = lambda x, default=0.0: float(x) if x is not None else default
        to_int = lambda x, default=0: int(float(x)) if x is not None else default
        return {
            "anchor": get1("anchor"),
            "value": get1("value"),
            "dominance": to_float(get1("dominance")),
            "size": to_int(get1("size")),
            "score": to_float(get1("score")),
            "cohesivity_pct": to_int(get1("cohesivity")),
            "chaining_pct": to_int(get1("chaining")),
            "cluster_id": to_int(get1("cluster_id")),
            "ts": get1("ts"),
            "text": text,
            "type": "decision",
        }
    except Exception:
        return None

def load_history_from_vector_db(days=90):
    """Pull decisions from vector DB within the time window."""
    _, meta = load_store()
    if not meta:
        return pd.DataFrame()
    rows = []
    cutoff = datetime.utcnow() - timedelta(days=days)
    for m in meta:
        t = m.get("text", "")
        if isinstance(t, str) and t.startswith("DECISION"):
            d = parse_decision_text(t)
            if d and d.get("ts"):
                try:
                    ts_dt = datetime.fromisoformat(d["ts"])
                except Exception:
                    ts_dt = cutoff
                if ts_dt >= cutoff:
                    rows.append({
                        "anchor": d["anchor"],
                        "value": d["value"],
                        "dominance": d["dominance"],
                        "size": d["size"],
                        "score": d["score"],
                        "cohesivity_pct": d["cohesivity_pct"],
                        "chaining_pct": d["chaining_pct"],
                        "cluster_id": d["cluster_id"],
                        "ts": d["ts"],
                        "ts_dt": ts_dt,
                        "text": d["text"],
                    })
    return pd.DataFrame(rows)

# ==================================================
# OUTCOME PERSISTENCE
# ==================================================
def render_outcome_text(d, outcome, impact, notes):
    """Persist a decision outcome in the vector DB."""
    clean_notes = (notes or "").replace("\n", " ").strip()
    return (
        "OUTCOME"
        f"|anchor:{d['anchor']}"
        f"|value:{d['value']}"
        f"|decision_cluster_id:{int(d['cluster_id'])}"
        f"|outcome:{str(outcome).lower()}"
        f"|impact:{int(impact)}"
        f"|dominance_at_decision:{round(float(d['dominance']),4)}"
        f"|score_at_decision:{round(float(d['score']),4)}"
        f"|cohesivity_at_decision:{int(d['cohesivity_pct'])}"
        f"|chaining_at_decision:{int(d['chaining_pct'])}"
        f"|notes:{clean_notes}"
        f"|ts:{now_iso()}"
    )

def parse_outcome_text(text: str):
    """Deserialize outcome text stored in vector DB."""
    if not isinstance(text, str) or not text.startswith("OUTCOME"):
        return None
    kv = parse_kv_pairs(text)
    try:
        get1 = lambda k: (kv.get(k, [None])[0])
        to_float = lambda x, default=0.0: float(x) if x is not None else default
        to_int = lambda x, default=0: int(float(x)) if x is not None else default
        return {
            "anchor": get1("anchor"),
            "value": get1("value"),
            "decision_cluster_id": to_int(get1("decision_cluster_id")),
            "outcome": (get1("outcome") or "").lower(),
            "impact": to_int(get1("impact")),
            "dominance_at_decision": to_float(get1("dominance_at_decision")),
            "score_at_decision": to_float(get1("score_at_decision")),
            "cohesivity_at_decision": to_int(get1("cohesivity_at_decision")),
            "chaining_at_decision": to_int(get1("chaining_at_decision")),
            "notes": get1("notes"),
            "ts": get1("ts"),
            "text": text,
            "type": "outcome",
        }
    except Exception:
        return None

def load_outcomes_from_vector_db(days=90):
    """Pull outcomes from vector DB within the window."""
    _, meta = load_store()
    if not meta:
        return pd.DataFrame()
    rows = []
    cutoff = datetime.utcnow() - timedelta(days=days)
    for m in meta:
        t = m.get("text", "")
        if isinstance(t, str) and t.startswith("OUTCOME"):
            o = parse_outcome_text(t)
            if o and o.get("ts"):
                try:
                    ts_dt = datetime.fromisoformat(o["ts"])
                except Exception:
                    ts_dt = cutoff
                if ts_dt >= cutoff:
                    rows.append({**o, "ts_dt": ts_dt})
    return pd.DataFrame(rows)

def outcome_metrics(df_outcomes, anchor, value, window_days=30):
    """Compute success rate and avg impact for given anchor=value within window."""
    if df_outcomes is None or df_outcomes.empty:
        return 0, 0, 0
    cutoff = datetime.utcnow() - timedelta(days=window_days)
    df = df_outcomes.copy()
    df = df[pd.to_datetime(df["ts"], errors="coerce") >= cutoff]
    df = df[(df["anchor"] == anchor) & (df["value"] == value)]
    total = len(df)
    if total == 0:
        return 0, 0, 0
    success_like = df["outcome"].isin(["success", "partial"])
    success_rate = int(100 * (success_like.sum() / total))
    avg_impact = int(df["impact"].mean()) if "impact" in df.columns and total > 0 else 0
    return success_rate, avg_impact, total

# ==================================================
# METRICS BASE FUNCS
# ==================================================
def entropy_from_counter(cnt: Counter) -> float:
    total = sum(cnt.values())
    if total == 0:
        return 0.0
    ps = [c / total for c in cnt.values()]
    return float(-sum(p * np.log(p + 1e-12) for p in ps))

def cluster_cohesivity_percent(cluster_texts, cluster_vectors, dominance, global_labels, global_vectors):
    """Combine silhouette compactness + inverse entropy + dominance to yield 0-100%."""
    sil = 0.0
    try:
        if (
            safe_len(global_vectors) >= 2
            and safe_len(set(global_labels)) >= 2
            and safe_len(global_vectors) == safe_len(global_labels)
        ):
            try:
                sil = silhouette_score(global_vectors, global_labels, metric="cosine")
            except Exception:
                sil = silhouette_score(global_vectors, global_labels, metric="euclidean")
    except Exception:
        sil = 0.0

    cnt = Counter()
    for t in cluster_texts:
        for part in str(t).split("|"):
            if ":" in part:
                a, v = part.split(":", 1)
                cnt[(a.strip(), v.strip())] += 1

    ent = entropy_from_counter(cnt)
    unique_pairs = len(cnt)
    max_ent = np.log(unique_pairs + 1e-12) if unique_pairs > 0 else 1.0
    inv_ent_norm = (1.0 - min(ent / max_ent, 1.0)) if unique_pairs > 0 else 0.0

    cohesivity = (0.5 * max(sil, 0.0)) + (0.5 * ((dominance * 0.6) + (inv_ent_norm * 0.4)))
    return int(max(0.0, min(cohesivity, 1.0)) * 100)

def chaining_percent(cluster_texts):
    """Adjacency chaining within records: observed sequential edges vs. possible edges."""
    edges_present = 0
    edges_possible = 0
    for t in cluster_texts:
        kvs = []
        for part in str(t).split("|"):
            if ":" in part:
                a, v = part.split(":", 1)
                kvs.append((a.strip(), v.strip()))
        if len(kvs) >= 2:
            edges_possible += len(kvs) - 1
            edges_present += len(kvs) - 1
    if edges_possible == 0:
        return 0
    return int((edges_present / edges_possible) * 100)

def broken_chain_reasons(dominance, size, cohesivity_pct, chaining_pct, cluster_texts, history_df, anchor, value):
    reasons = []
    vals = []
    for t in cluster_texts:
        for part in str(t).split("|"):
            if ":" in part:
                a, v = part.split(":", 1)
                if a.strip() == str(anchor).strip():
                    vals.append(v.strip())
    if len(set(vals)) > 1:
        reasons.append("⚠️ Conflicting values for the same anchor within cluster (inconsistent signal).")
    if cohesivity_pct < 50:
        reasons.append("⚠️ Low cohesivity (weak agreement / high entropy / low compactness).")
    if dominance < 0.5 or size < 6:
        reasons.append("ℹ️ Weak dominance or limited records; not enough support for a strong chain.")
    hist_subset = history_df[(history_df["anchor"] == anchor) & (history_df["value"] == value)] if not history_df.empty else pd.DataFrame()
    if len(hist_subset) >= 3:
        med_dom = float(hist_subset["dominance"].median())
        if dominance < (med_dom - 0.05):
            reasons.append("🔄 Historical drift: current dominance dropped vs. median history.")
    parse_rate = np.mean([1 if ":" in part else 0 for t in cluster_texts for part in str(t).split("|")]) if cluster_texts else 0
    if parse_rate < 0.6:
        reasons.append("🧩 Schema quality issues (few parsable key:value pairs).")
    if chaining_pct < 40 and not reasons:
        reasons.append("🪢 Low chaining continuity without clear cause; consider strengthening data linkage or feature engineering.")
    return reasons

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

def decision_stability_percent(history_df, anchor, value, window_days=30):
    """Stability proxy: frequency + avg dominance over window."""
    if history_df is None or history_df.empty:
        return 0
    cutoff = datetime.utcnow() - timedelta(days=window_days)
    hist = history_df.copy()
    hist = hist[pd.to_datetime(hist["ts"], errors="coerce") >= cutoff]
    if hist.empty:
        return 0
    total = len(hist)
    freq = len(hist[(hist["anchor"] == anchor) & (hist["value"] == value)])
    avg_dom = float(hist["dominance"].mean()) if total > 0 else 0.0
    stability = 0.6 * (freq / total) + 0.4 * min(max(avg_dom, 0.0), 1.0)
    return int(max(0.0, min(stability, 1.0)) * 100)

# ==================================================
# ACTIONABLE COLUMN INSIGHTS
# ==================================================
ACTIONABLE_KEYS = {
    "status": ["status", "state", "decision", "result", "outcome", "stage"],
    "reason": ["reason", "reasons", "cause", "note", "remarks", "explanation"],
    "role": ["role", "candidate_role", "profile", "position"],
    "required_role": ["required_role", "target_role", "demand_role", "job_role"],
    "match_score": ["match", "fit", "score", "alignment", "similarity", "compatibility"],
    "priority": ["priority", "severity", "urgency"],
}

SUCCESS_TERMS = {
    "success", "selected", "hired", "allocated", "assigned", "approved", "done", "completed", "pass"
}
FAILURE_TERMS = {
    "failure", "failed", "rejected", "released", "deallocated", "cancelled", "declined", "no", "drop"
}
PENDING_TERMS = {
    "pending", "in progress", "ongoing", "review", "hold", "waiting", "todo"
}

def parse_kv(text: str) -> dict:
    """Return a dict 'key' -> list of values from 'A: B | C: D' text."""
    out = defaultdict(list)
    for part in str(text).split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if k and v:
                out[k].append(v)
    return out

def find_any(kv: dict, key_group: list) -> list:
    """Return flattened list of values for any synonym key in group."""
    vals = []
    for k in key_group:
        vals.extend(kv.get(k.lower(), []))
    return vals

def normalize_status(raw: str) -> str:
    s = str(raw).strip().lower()
    s_clean = re.sub(r"[^a-z0-9 ]+", " ", s)
    if any(t in s_clean for t in SUCCESS_TERMS):
        return "success"
    if any(t in s_clean for t in FAILURE_TERMS):
        return "failure"
    if any(t in s_clean for t in PENDING_TERMS):
        return "pending"
    return "other"

def jaccard(a: str, b: str) -> float:
    A = set(re.findall(r"[a-z0-9]+", str(a).lower()))
    B = set(re.findall(r"[a-z0-9]+", str(b).lower()))
    if not A and not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))

def numeric_score(vals: list) -> float:
    """Extract average numeric score (0-100 scale) from strings like '85', 'fit=0.72', 'match: 75%'."""
    nums = []
    for v in vals:
        found = re.findall(r"(\d+(?:\.\d+)?)", str(v))
        for f in found:
            x = float(f)
            if x <= 1.0:
                nums.append(x * 100.0)
            else:
                nums.append(x)
    if not nums:
        return 0.0
    return float(np.mean([min(100.0, max(0.0, n)) for n in nums]))

def role_alignment(role_vals: list, req_role_vals: list, anchor: str, value: str) -> float:
    """
    Estimate role match % using:
    - Jaccard similarity between role and required_role (best pair)
    - Bonus if anchor=value text appears in either role side (skill/keyword alignment)
    Returns 0..100.
    """
    best = 0.0
    for r in role_vals or [""]:
        for rr in req_role_vals or [""]:
            best = max(best, jaccard(r, rr))
    av = f"{anchor} {value}".strip().lower()
    bonus = 0.0
    if any(av in str(r).lower() for r in role_vals) or any(av in str(rr).lower() for rr in req_role_vals):
        bonus = 0.15
    return int(min(1.0, best + bonus) * 100)

def actionable_insights_for_cluster(cluster_texts: list, anchor: str, value: str) -> dict:
    """
    Compute human-readable, actionable efficacy using in-cluster records:
    - Status distribution (success/failure/pending/other)
    - Reasons top-5
    - Role match % (alignment between role and required_role, with anchor-value bonus)
    - Match score avg (0..100)
    - Actionable Efficacy % (weighted on real-world signals)
    """
    status_counts = Counter()
    reasons = Counter()
    role_matches = []
    match_scores = []

    for t in cluster_texts:
        kv = parse_kv(t)

        st_vals = find_any(kv, ACTIONABLE_KEYS["status"])
        if st_vals:
            for s in st_vals:
                status_counts[normalize_status(s)] += 1

        rs_vals = find_any(kv, ACTIONABLE_KEYS["reason"])
        for rv in rs_vals:
            reasons[re.sub(r"\s+", " ", rv.strip().lower())] += 1

        role_vals = find_any(kv, ACTIONABLE_KEYS["role"])
        req_role_vals = find_any(kv, ACTIONABLE_KEYS["required_role"])
        if role_vals or req_role_vals:
            role_matches.append(role_alignment(role_vals, req_role_vals, anchor, value))

        ms_vals = find_any(kv, ACTIONABLE_KEYS["match_score"])
        match_scores.append(numeric_score(ms_vals))

    total_status = sum(status_counts.values())
    success_rate = int(100 * (status_counts.get("success", 0) / total_status)) if total_status > 0 else 0
    failure_rate = int(100 * (status_counts.get("failure", 0) / total_status)) if total_status > 0 else 0
    pending_rate = int(100 * (status_counts.get("pending", 0) / total_status)) if total_status > 0 else 0

    role_match_pct = int(np.mean(role_matches)) if role_matches else 0
    avg_match_score = int(np.mean(match_scores)) if match_scores else 0

    actionable_efficacy = int(0.6 * success_rate + 0.25 * role_match_pct + 0.15 * avg_match_score)
    top_reasons = [r for r, _ in reasons.most_common(5)]

    return {
        "success_rate": success_rate,
        "failure_rate": failure_rate,
        "pending_rate": pending_rate,
        "role_match_pct": role_match_pct,
        "avg_match_score": avg_match_score,
        "actionable_efficacy_pct": actionable_efficacy,
        "top_reasons": top_reasons,
        "status_counts": dict(status_counts),
    }

def qualitative_badge(pct: int, high=70, low=50, good_label="✅ High", mid_label="⚠️ Moderate", low_label="🔍 Weak"):
    if pct >= high: return f"{good_label} ({pct}%)"
    if pct >= low: return f"{mid_label} ({pct}%)"
    return f"{low_label} ({pct}%)"

# ==================================================
# UPLOAD & INGESTION
# ==================================================
st.header("📥 Upload & Update System")

uploaded_files = st.file_uploader("Upload Excel / PDF / DOCX / TXT", accept_multiple_files=True)

if st.button("🚀 Ingest & Update") and uploaded_files:
    records, texts = [], []

    for f in uploaded_files:
        # ---------- EXCEL ----------
        if f.name.endswith(".xlsx"):
            df = pd.read_excel(f)
            for _, r in df.iterrows():
                t = " | ".join(f"{c}: {r[c]}" for c in df.columns if pd.notna(r[c])).strip()
                if t:
                    records.append({"text": t, "source_file": f.name, "type": "excel"})
                    texts.append(t)

        # ---------- PDF ----------
        elif f.name.endswith(".pdf"):
            reader = PdfReader(f)
            for p in reader.pages:
                txt = (p.extract_text() or "").strip()
                if txt:
                    records.append({"text": txt, "source_file": f.name, "type": "document"})
                    texts.append(txt)

        # ---------- DOCX ----------
        elif f.name.endswith(".docx"):
            docx_obj = Document(f)
            for p in docx_obj.paragraphs:
                txt = p.text.strip()
                if txt:
                    records.append({"text": txt, "source_file": f.name, "type": "document"})
                    texts.append(txt)

        # ---------- TXT ----------
        else:
            content = f.read().decode("utf-8", errors="ignore")
            for block in content.split("\n\n"):
                txt = block.strip()
                if txt:
                    records.append({"text": txt, "source_file": f.name, "type": "document"})
                    texts.append(txt)

    if texts:
        train_incremental(texts)
        vectors = encode_texts(texts)
        add_records(vectors, records)
        st.success(f"System updated with {len(records)} new records (persisted in vector DB).")

# ==================================================
# LOAD VECTOR DB
# ==================================================
_, meta = load_store()
if not meta:
    st.stop()

# ==================================================
# FILTER OUT DECISION/OUTCOME RECORDS FOR CLUSTERING
# ==================================================
data_meta = [m for m in meta if m.get("text") and not str(m.get("text")).startswith(("DECISION", "OUTCOME"))]
texts = [m["text"] for m in data_meta]
vectors = encode_texts(texts) if safe_len(texts) > 0 else []
vectors = unify_vectors(vectors)
n_samples = vectors.shape[0]

# ==================================================
# ANCHOR FLEXIBILITY UI
# ==================================================
# Gather candidate anchors across all data to help selection
candidate_anchor_set = set()
for t in texts:
    kv = parse_kv_pairs(t)
    for k in kv.keys():
        candidate_anchor_set.add(k.strip())
candidate_anchors = sorted(list(candidate_anchor_set))

st.subheader("🎯 Anchor Strategy")
anchor_mode = st.selectbox("How should the anchor be chosen?", ["Auto (Top Frequency)", "Pick Anchor", "Pattern Contains"], index=0)
selected_anchor_key = None
anchor_pattern = None
if anchor_mode == "Pick Anchor":
    if candidate_anchors:
        selected_anchor_key = st.selectbox("Choose anchor key", options=candidate_anchors)
    else:
        st.info("No candidate anchors detected yet; falling back to Auto.")
        anchor_mode = "Auto (Top Frequency)"
elif anchor_mode == "Pattern Contains":
    anchor_pattern = st.text_input("Anchor key contains...", value="")

# ==================================================
# CLUSTERING (ROBUST)
# ==================================================
max_k = 3
if n_samples >= 2:
    k = min(max_k, n_samples)
else:
    k = 1

if n_samples >= 2 and k >= 2:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(vectors)
else:
    labels = np.zeros(n_samples, dtype=int)

# ==================================================
# BUILD CLUSTERS
# ==================================================
clusters = defaultdict(list)
for lbl, r in zip(labels, data_meta):
    clusters[int(lbl)].append(r)

# ==================================================
# ANCHOR SELECTION LOGIC
# ==================================================
def pick_anchor_value(counter: Counter, anchor_mode: str, selected_anchor_key: str = None, anchor_pattern: str = None):
    """Return (anchor, value, freq) based on current strategy. None if not found."""
    if not counter:
        return None
    if anchor_mode == "Auto (Top Frequency)":
        (anchor, value), freq = counter.most_common(1)[0]
        return anchor, value, freq
    if anchor_mode == "Pick Anchor" and selected_anchor_key:
        filtered = [((a, v), c) for ((a, v), c) in counter.items() if a == selected_anchor_key]
        if not filtered:
            return None
        ((anchor, value), freq) = max(filtered, key=lambda x: x[1])
        return anchor, value, freq
    if anchor_mode == "Pattern Contains" and anchor_pattern:
        ap = anchor_pattern.strip().lower()
        filtered = [((a, v), c) for ((a, v), c) in counter.items() if ap in a.lower()]
        if not filtered:
            return None
        ((anchor, value), freq) = max(filtered, key=lambda x: x[1])
        return anchor, value, freq
    (anchor, value), freq = counter.most_common(1)[0]
    return anchor, value, freq

# ==================================================
# BUILD UNIFIED DECISION POOL
# ==================================================
decision_pool = []

global_labels = labels
global_vectors = vectors

for cid, recs in clusters.items():
    size = len(recs)
    if size == 0:
        continue

    counter = Counter()
    cluster_texts = [r["text"] for r in recs if r.get("text")]

    for r in recs:
        for part in str(r["text"]).split("|"):
            if ":" in part:
                k_, v_ = part.split(":", 1)
                counter[(k_.strip(), v_.strip())] += 1

    if not counter:
        continue

    picked = pick_anchor_value(counter, anchor_mode, selected_anchor_key, anchor_pattern)
    if picked is None:
        continue

    (anchor, value, freq) = picked
    dominance = freq / max(size, 1)

    if dominance < 0.4:
        continue  # Ignore MONITOR signals

    cluster_vecs = encode_texts(cluster_texts) if safe_len(cluster_texts) > 0 else []
    cluster_vecs = unify_vectors(cluster_vecs)

    cohesivity_pct = cluster_cohesivity_percent(cluster_texts, cluster_vecs, dominance, global_labels, global_vectors)
    chaining_pct = chaining_percent(cluster_texts)
    score = signal_score(dominance, size)

    decision_pool.append({
        "cluster_id": cid,
        "anchor": anchor,
        "value": value,
        "dominance": dominance,
        "size": size,
        "score": score,
        "cohesivity_pct": cohesivity_pct,
        "chaining_pct": chaining_pct,
        "records": recs
    })

# Sort & select top-3
decision_pool.sort(key=lambda x: x["score"], reverse=True)
top_decisions = decision_pool[:3]

# ==================================================
# PERSIST DECISIONS IN VECTOR DB
# ==================================================
if safe_len(top_decisions) > 0:
    decision_texts = [render_decision_text(d) for d in top_decisions]
    decision_vectors = encode_texts(decision_texts)
    decision_vectors = unify_vectors(decision_vectors)
    decision_records = [{"text": txt, "source_file": "decision", "type": "decision"} for txt in decision_texts]
    add_records(decision_vectors, decision_records)

# ==================================================
# HISTORY & OUTCOMES FROM VECTOR DB
# ==================================================
df_history = load_history_from_vector_db(days=90)
df_outcomes = load_outcomes_from_vector_db(days=90)

# ==================================================
# HUMAN-READABLE DECISION DISPLAY USING ACTIONABLE COLUMNS
# ==================================================
st.header("🧠 Top-3 Unified Decisions")

for i, d in enumerate(top_decisions, 1):
    decision_type = "ACT" if d["dominance"] >= 0.6 else "REVIEW"
    action = predict_action(d["anchor"], d["value"], d["dominance"], d["size"])

    # Derive actionable insights from cluster records
    cluster_texts = [r["text"] for r in d["records"] if r.get("text")]
    ai = actionable_insights_for_cluster(cluster_texts, d["anchor"], d["value"])

    # Historical context
    stability_pct = decision_stability_percent(df_history, d["anchor"], d["value"], window_days=30)
    success_rate_pct_hist, avg_impact_hist, total_outcomes_hist = outcome_metrics(df_outcomes, d["anchor"], d["value"], window_days=30)
    true_efficacy_pct = int(0.5 * stability_pct + 0.5 * success_rate_pct_hist)

    # Badges
    signal_strength_badge = qualitative_badge(int(d["dominance"] * 100))
    cohesion_badge = qualitative_badge(d["cohesivity_pct"])
    chaining_badge = qualitative_badge(d["chaining_pct"])
    actionable_efficacy_badge = qualitative_badge(ai["actionable_efficacy_pct"], good_label="✅ Strong efficacy", mid_label="⚠️ Mixed efficacy")
    stability_badge = qualitative_badge(stability_pct, good_label="✅ Stable", mid_label="⚠️ Some volatility")
    outcome_badge = qualitative_badge(success_rate_pct_hist, good_label="✅ Positive outcomes", mid_label="⚠️ Mixed outcomes")
    true_eff_badge = qualitative_badge(true_efficacy_pct, good_label="✅ High confidence", mid_label="⚠️ Monitor")

    # Header
    st.markdown(f"""
### {i}. **{decision_type}: {action}**
**Scope:** `{d['anchor']} = {d['value']}`  
""")

    # Quick badges
    st.markdown(f"""
**Signal Strength:** {signal_strength_badge}  
**Pattern Cohesion:** {cohesion_badge}  
**Continuity:** {chaining_badge}  
**Actionable Efficacy (from status/role/match):** {actionable_efficacy_badge}  
**Historical Stability (30d):** {stability_badge}  
**Outcome Success (30d):** {outcome_badge} (n={total_outcomes_hist}, avg impact {avg_impact_hist})  
**True Efficacy (30d):** {true_eff_badge}  
""")

    # Narrative
    st.markdown(f"""
#### 🧠 Insight Summary
- Current signal is **{ 'strong' if d['dominance'] >= 0.6 else 'moderate' }** and the pattern is **{ 'cohesive' if d['cohesivity_pct'] >= 70 else 'mixed' }**.  
- **Actionable signals** indicate **success rate {ai['success_rate']}%**, **role match {ai['role_match_pct']}%**, and **match score {ai['avg_match_score']}%**.  
- **Top reasons observed:** {', '.join(ai['top_reasons']) if ai['top_reasons'] else '—'}  
- **Status mix:** success {ai['success_rate']}%, failure {ai['failure_rate']}%, pending {ai['pending_rate']}%.  
- Past decisions on this scope show **stability {stability_pct}%** and **outcomes {success_rate_pct_hist}%** → **overall confidence {true_efficacy_pct}%**.
""")

    # Diagnostics
    reasons_diag = broken_chain_reasons(d["dominance"], d["size"], d["cohesivity_pct"], d["chaining_pct"], cluster_texts, df_history, d["anchor"], d["value"])
    if reasons_diag or (ai["failure_rate"] > 0 and ai["success_rate"] < 60):
        with st.expander("🔍 Attention areas and diagnostics"):
            if ai["failure_rate"] > 0 and ai["success_rate"] < 60:
                st.write("• Outcome signals show **non-trivial failure rate**; review underlying reasons and role alignment.")
            for rsn in reasons_diag:
                st.write("•", rsn)

    # Evidence records
    with st.expander("📄 Records driving this decision"):
        for r in d["records"][:10]:
            st.write("•", r["text"])

# ==================================================
# SELECT DECISION TO EXPLAIN (REQUIRED)
# ==================================================
st.header("🧭 Select Decision to Explain")

if not top_decisions:
    st.info("No actionable decisions available.")
    st.stop()

decision_labels = [
    f"{i+1}. {d['anchor']} = {d['value']} "
    f"({'ACT' if d['dominance'] >= 0.6 else 'REVIEW'})"
    for i, d in enumerate(top_decisions)
]

selected_index = st.selectbox("Choose a decision", options=list(range(len(top_decisions))), format_func=lambda i: decision_labels[i])
selected_decision = top_decisions[selected_index]

# ==================================================
# OUTCOME LOGGER (EVALUATE DECISIONS TAKEN)
# ==================================================
st.subheader("📊 Evaluate Decision Outcome")

outcome_choice = st.selectbox("Outcome", ["Success", "Partial", "Failure", "Cancelled"], index=0)
impact_num = st.number_input("Impact (0-100)", min_value=0, max_value=100, value=50)
notes_text = st.text_area("Notes (optional)", value="")

if st.button("💾 Save Outcome"):
    outcome_text = render_outcome_text(selected_decision, outcome_choice, impact_num, notes_text)
    outcome_vectors = encode_texts([outcome_text])
    outcome_vectors = unify_vectors(outcome_vectors)
    outcome_records = [{"text": outcome_text, "source_file": "outcome", "type": "outcome"}]
    add_records(outcome_vectors, outcome_records)
    st.success("Outcome saved to the vector DB.")

# Show current outcome metrics for the selected decision
sr_pct, avg_imp, n_out = outcome_metrics(df_outcomes, selected_decision["anchor"], selected_decision["value"], window_days=30)
stab_pct = decision_stability_percent(df_history, selected_decision["anchor"], selected_decision["value"], window_days=30)
true_eff = int(0.5 * stab_pct + 0.5 * sr_pct)
st.info(f"**Current Outcome Success Rate (30d):** {sr_pct}% (n={n_out}, avg impact={avg_imp}) • **Decision Stability (30d):** {stab_pct}% • **True Efficacy (30d):** {true_eff}%")

# ==================================================
# EXPLAINABLE TOPOLOGY
# ==================================================
st.header("🕸️ Decision Explanation Topology")

def render_explainable_topology(d):
    G = nx.DiGraph()

    signal_node = "SIGNAL"
    G.add_node(signal_node, label=f"{d['anchor']} = {d['value']}", color="#8E44AD", size=28)

    cluster_node = "CLUSTER"
    G.add_node(cluster_node,
               label=(f"Cluster Pattern\n"
                      f"Dominance: {int(d['dominance']*100)}%\n"
                      f"Cohesivity: {d['cohesivity_pct']}%\n"
                      f"Chaining: {d['chaining_pct']}%\n"
                      f"Records: {d['size']}"),
               color="#3498DB", size=26)

    decision = "ACT" if d["dominance"] >= 0.6 else "REVIEW"
    action = predict_action(d["anchor"], d["value"], d["dominance"], d["size"])

    decision_node = "DECISION"
    G.add_node(decision_node, label=f"{decision}\n{action}", color="red" if decision == "ACT" else "orange", size=32)

    G.add_edge(signal_node, cluster_node, arrows="to")
    G.add_edge(cluster_node, decision_node, arrows="to")

    net = Network(height="450px", width="100%", directed=True, bgcolor="#ffffff")
    net.from_nx(G)
    net.set_options("""
    { "physics": { "enabled": false },
      "edges": { "arrows": { "to": { "enabled": true } } }
    }""")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        components.html(open(f.name).read(), height=480)

render_explainable_topology(selected_decision)

with st.expander("📄 Evidence Records (Selected Decision)"):
    for r in selected_decision["records"][:12]:
        st.write("•", r["text"])
