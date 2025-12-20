import streamlit as st
import pandas as pd
from collections import defaultdict, Counter
from sklearn.cluster import KMeans

from vector_store import load_store, add_records
from local_encoder import train_incremental, encode_texts

from PyPDF2 import PdfReader
from docx import Document

from pyvis.network import Network
import networkx as nx
import tempfile
import streamlit.components.v1 as components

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
""")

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
        # ---------- EXCEL ----------
        if f.name.endswith(".xlsx"):
            df = pd.read_excel(f)
            for _, r in df.iterrows():
                t = " | ".join(
                    f"{c}: {r[c]}" for c in df.columns if pd.notna(r[c])
                )
                records.append({
                    "text": t,
                    "source_file": f.name,
                    "type": "excel"
                })
                texts.append(t)

        # ---------- PDF ----------
        elif f.name.endswith(".pdf"):
            for p in PdfReader(f).pages:
                if p.extract_text():
                    records.append({
                        "text": p.extract_text(),
                        "source_file": f.name,
                        "type": "document"
                    })
                    texts.append(p.extract_text())

        # ---------- DOCX ----------
        elif f.name.endswith(".docx"):
            for p in Document(f).paragraphs:
                if p.text.strip():
                    records.append({
                        "text": p.text,
                        "source_file": f.name,
                        "type": "document"
                    })
                    texts.append(p.text)

        # ---------- TXT ----------
        else:
            content = f.read().decode("utf-8", errors="ignore")
            for block in content.split("\n\n"):
                if block.strip():
                    records.append({
                        "text": block,
                        "source_file": f.name,
                        "type": "document"
                    })
                    texts.append(block)

    train_incremental(texts)
    vectors = encode_texts(texts)
    add_records(vectors, records)

    st.success(f"System updated with {len(records)} new records.")

# ==================================================
# LOAD VECTOR DB
# ==================================================
_, meta = load_store()
if not meta:
    st.stop()

# ==================================================
# ML CLUSTERING
# ==================================================
texts = [m["text"] for m in meta]
vectors = encode_texts(texts)

k = min(3, len(vectors))
labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(vectors)

clusters = defaultdict(list)
for lbl, r in zip(labels, meta):
    clusters[lbl].append(r)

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
# BUILD UNIFIED DECISION POOL
# ==================================================
decision_pool = []

for cid, recs in clusters.items():
    size = len(recs)
    counter = Counter()

    for r in recs:
        for part in r["text"].split("|"):
            if ":" in part:
                k_, v_ = part.split(":", 1)
                counter[(k_.strip(), v_.strip())] += 1

    if not counter:
        continue

    (anchor, value), freq = counter.most_common(1)[0]
    dominance = freq / size

    if dominance < 0.4:
        continue  # Ignore MONITOR signals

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
st.header("🧠 Top-3 Unified Decisions")

for i, d in enumerate(top_decisions, 1):
    decision = "ACT" if d["dominance"] >= 0.6 else "REVIEW"
    action = predict_action(
        d["anchor"], d["value"], d["dominance"], d["size"]
    )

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

selected_index = st.selectbox(
    "Choose a decision",
    options=list(range(len(top_decisions))),
    format_func=lambda i: decision_labels[i]
)

selected_decision = top_decisions[selected_index]



st.header("🕸️ Decision Explanation Topology")

def render_explainable_topology(d):
    G = nx.DiGraph()

    # Fixed vertical layout
    positions = {
        "signal": (0, 0),
        "cluster": (0, -150),
        "decision": (0, -300),
    }

    # ---------- Signal ----------
    signal_node = "SIGNAL"
    G.add_node(
        signal_node,
        label=f"{d['anchor']} = {d['value']}",
        color="#8E44AD",
        size=28
    )

    # ---------- Cluster ----------
    cluster_node = "CLUSTER"
    G.add_node(
        cluster_node,
        label=(
            f"Cluster Pattern\n"
            f"Dominance: {int(d['dominance']*100)}%\n"
            f"Records: {d['size']}"
        ),
        color="#3498DB",
        size=26
    )

    # ---------- Decision + Action ----------
    decision = "ACT" if d["dominance"] >= 0.6 else "REVIEW"
    action = predict_action(
        d["anchor"], d["value"], d["dominance"], d["size"]
    )

    decision_node = "DECISION"
    G.add_node(
        decision_node,
        label=f"{decision}\n{action}",
        color="red" if decision == "ACT" else "orange",
        size=32
    )

    # ---------- Edges ----------
    G.add_edge(signal_node, cluster_node, arrows="to")
    G.add_edge(cluster_node, decision_node, arrows="to")

    # ---------- Render ----------
    net = Network(
        height="450px",
        width="100%",
        directed=True,
        bgcolor="#ffffff"
    )

    net.from_nx(G)

    net.set_options("""
    {
      "physics": { "enabled": false },
      "edges": {
        "arrows": { "to": { "enabled": true } }
      }
    }
    """)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
        net.save_graph(f.name)
        components.html(open(f.name).read(), height=480)

render_explainable_topology(selected_decision)

with st.expander("📄 Evidence Records"):
    for r in selected_decision["records"][:12]:
        st.write("•", r["text"])

