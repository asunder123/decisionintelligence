
# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
from collections import defaultdict, Counter
import itertools
import math
import warnings

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import classification_report
from sklearn.feature_selection import mutual_info_classif
import graphviz
import matplotlib.pyplot as plt

# Vector DB interfaces
from vector_store import load_store, add_records

warnings.filterwarnings("ignore")

# ==================================================
# APP SETUP
# ==================================================
st.set_page_config(layout="wide")
st.title("🌲 Business Decision Flow from Vector DB")

st.markdown("""
This app helps **non-technical users** discover **business decisions** in your data:
1) Reads records from your **vector database** (`key: value` pairs).  
2) **Pre‑correlates** columns to find **drivers** and **outcomes**.  
3) Offers **outcome‑like** or **statistically dependent** columns as the **Target** (with reasons).  
4) Builds features (top‑K one‑hot + numeric + text‑shape).  
5) Trains a Decision Tree and renders a **business-friendly flowchart**.  
6) Exports **Tree (SVG/DOT)**, **Predictions CSV**, **Rules**, and **Feature Importance CSV**.
""")

# ==================================================
# BASIC HELPERS
# ==================================================
def parse_kv(text: str) -> dict:
    """Parse 'A: B | C: D' into dict: lowercased key -> list of values."""
    out = defaultdict(list)
    for part in str(text).split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()].append(v.strip())
    return out

def extract_numeric(s: str) -> float:
    """Extract a representative number; map 0..1 to 0..100."""
    nums = re.findall(r"([+-]?\d+(?:\.\d+)?)", str(s))
    if not nums:
        return np.nan
    x = float(nums[0])
    return x * 100.0 if 0.0 <= x <= 1.0 else x

def token_count(s: str) -> int:
    """Simple text-shape feature: number of alphanumeric tokens."""
    return len(re.findall(r"[a-zA-Z0-9]+", str(s)))

def make_business_name(raw_name: str) -> str:
    """Map technical feature names to business-friendly labels."""
    if "==" in raw_name:
        col, val = raw_name.split("==", 1)
        return f"{col.capitalize()} is '{val}'"
    elif "__num_mean" in raw_name:
        col = raw_name.replace("__num_mean", "")
        return f"Average {col.capitalize()}"
    elif "__tok_mean" in raw_name:
        col = raw_name.replace("__tok_mean", "")
        return f"Text complexity of {col.capitalize()}"
    else:
        return raw_name.capitalize()

def entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    ps = [c / total for c in counter.values()]
    return float(-sum(p * np.log(p + 1e-12) for p in ps))

def looks_like_id_key(k: str) -> bool:
    """Downrank keys that look like IDs/technical identifiers."""
    k = k.lower()
    return any(tok in k for tok in ["id", "uuid", "guid", "hash", "sid", "rid", "accountid"])

# Sensible default mapping from labels to actions (can be overridden in UI)
def default_action_for_label(label: str) -> str:
    l = str(label).lower()
    if any(tok in l for tok in ["alloc", "approve", "success", "selected", "hire", "enable", "green"]):
        return "Allocate Resources"
    if any(tok in l for tok in ["release", "reject", "fail", "cancel", "dealloc", "disable", "red"]):
        return "Release Capacity"
    return "Review Allocation"

# ==================================================
# LOAD DATA
# ==================================================
_, meta = load_store()
records = [
    m for m in meta
    if isinstance(m.get("text", ""), str)
    and not m["text"].startswith(("DECISION", "OUTCOME", "MODEL"))
]
if not records:
    st.error("No records found in vector DB.")
    st.stop()

st.success(f"✅ Loaded {len(records)} records from your vector DB.")

# ==================================================
# DISCOVER COLUMNS & VALUES (Profiles)
# ==================================================
key_counts = Counter()
value_counts_by_key = defaultdict(Counter)
numeric_ratio_by_key = Counter()
sample_values_by_key = defaultdict(list)

for m in records:
    kv = parse_kv(m["text"])
    for k, vals in kv.items():
        key_counts[k] += 1
        # Sample & numeric shape
        seen = 0
        numlike = 0
        for v in vals:
            value_counts_by_key[k][v] += 1
            if seen < 5:
                sample_values_by_key[k].append(v)
            seen += 1
            if not np.isnan(extract_numeric(v)):
                numlike += 1
        if seen > 0:
            numeric_ratio_by_key[k] += numlike / seen

# normalize numeric ratio to average per record occurrence
for k in numeric_ratio_by_key:
    numeric_ratio_by_key[k] = numeric_ratio_by_key[k] / max(1, key_counts[k])

st.subheader("🧭 Discovered Columns")
st.dataframe(
    pd.DataFrame({
        "Column": list(key_counts.keys()),
        "Coverage (#records)": [key_counts[k] for k in key_counts.keys()],
        "Likely Numeric (0..1)": [round(numeric_ratio_by_key[k], 2) for k in key_counts.keys()],
        "Distinct Values": [len(value_counts_by_key[k]) for k in key_counts.keys()]
    }).sort_values(["Coverage (#records)","Distinct Values"], ascending=[False, True]),
    use_container_width=True
)

with st.expander("🔎 Sample values per column (top 5)"):
    sample_df = pd.DataFrame({
        "Column": list(key_counts.keys()),
        "Samples": [
            ", ".join([v for v, _ in value_counts_by_key[k].most_common(5)])
            for k in key_counts.keys()
        ]
    }).sort_values("Column")
    st.dataframe(sample_df, use_container_width=True)

# ==================================================
# BUILD DATASET (generic)
# ==================================================
@st.cache_data(show_spinner=False)
def build_dataset(records, target_key, top_classes, topK=10):
    # Global top-K categorical values per (non-target) column
    col_top_values = {}
    for k, counter in value_counts_by_key.items():
        if k == target_key:
            continue
        # auto-fit K via sqrt heuristic
        K = max(3, min(topK, int(np.sqrt(len(counter))) + 3))
        col_top_values[k] = [v for v, _ in counter.most_common(K)]

    rows = []
    for m in records:
        kv = parse_kv(m["text"])
        if target_key not in kv:
            continue
        # Use first target value present
        tval = kv[target_key][0]
        label = tval if tval in top_classes else "Other"

        feats = {}
        # One-hot encodings for top categorical values
        for k, tops in col_top_values.items():
            vals = kv.get(k, [])
            present_set = set(vals)
            for v in tops:
                feats[f"{k}=={v}"] = 1 if v in present_set else 0

        # Numeric features (mean per column)
        for k in kv.keys():
            if k == target_key:
                continue
            nums = [extract_numeric(v) for v in kv.get(k, [])]
            nums_clean = [x for x in nums if not np.isnan(x)]
            feats[f"{k}__num_mean"] = float(np.mean(nums_clean)) if nums_clean else 0.0

        # Text-shape features (avg tokens per column)
        for k in kv.keys():
            if k == target_key:
                continue
            toks = [token_count(v) for v in kv.get(k, [])]
            feats[f"{k}__tok_mean"] = float(np.mean(toks)) if toks else 0.0

        rows.append({"label": label, **feats})

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Drop zero-variance columns
    nunique = df.nunique(dropna=False)
    keep_cols = [c for c in df.columns if c == "label" or nunique[c] > 1]
    return df[keep_cols]

# ==================================================
# BUSINESS-ORIENTED TARGET DISCOVERY
# ==================================================
ACTION_TOKENS = {
    "approve", "approved", "approval",
    "reject", "rejected", "decline", "declined",
    "allocate", "allocated", "allocation",
    "dealloc", "release", "released", "cancel", "cancelled", "canceled",
    "success", "successful", "fail", "failed",
    "hire", "hired", "selected", "shortlisted", "offer",
    "escalate", "escalated", "green", "amber", "red", "blocked", "closed", "open"
}
ACTION_LIKE_COLUMN_TOKENS = {
    "status", "decision", "outcome", "result", "action",
    "resolution", "disposition", "approval", "allocation", "severity", "priority"
}

def is_action_like_value(v: str) -> bool:
    t = str(v).strip().lower()
    return any(tok in t for tok in ACTION_TOKENS)

def is_actionable_target(key: str, value_counter: Counter) -> bool:
    """Heuristic: (a) column name looks 'decision-like' OR (b) any top values look like decisions."""
    k = str(key).lower()
    name_ok = any(tok in k for tok in ACTION_LIKE_COLUMN_TOKENS)
    if name_ok:
        return True
    for v, _ in value_counter.most_common(15):
        if is_action_like_value(v):
            return True
    return False

# ==================================================
# PRE-CORRELATION ACROSS VECTOR DB KEYS (business explainer)
# ==================================================
@st.cache_data(show_spinner=False)
def presence_matrix(records, eligible_keys):
    # n x m binary presence of keys in each record
    mat = np.zeros((len(records), len(eligible_keys)), dtype=np.float32)
    for i, m in enumerate(records):
        kv = parse_kv(m["text"])
        present = set(kv.keys())
        for j, k in enumerate(eligible_keys):
            if k in present:
                mat[i, j] = 1.0
    return mat

def phi_corr_binary(x, y):
    """Phi coefficient for binary arrays; equals Pearson on {0,1}."""
    x_bar = x.mean()
    y_bar = y.mean()
    denom = math.sqrt(x_bar*(1-x_bar)*y_bar*(1-y_bar)) + 1e-12
    return float(((x*y).mean() - x_bar*y_bar) / denom)

@st.cache_data(show_spinner=False)
def precorrelate_keys(records, key_counts, max_keys=25, min_coverage=0.1):
    """Return keys, phi-corr matrix and a co-occurrence lift matrix."""
    n = len(records)
    # choose top keys by coverage, filter by min coverage & avoid obvious IDs
    sorted_keys = sorted(
        [k for k in key_counts.keys() if (key_counts[k]/max(1,n)) >= min_coverage and not looks_like_id_key(k)],
        key=lambda k: key_counts[k], reverse=True
    )[:max_keys]
    if not sorted_keys:
        return [], np.zeros((0,0)), np.zeros((0,0))

    M = presence_matrix(records, sorted_keys)  # n x m
    m = M.shape[1]
    phi = np.zeros((m, m), dtype=np.float32)
    lift = np.ones((m, m), dtype=np.float32)
    p = M.mean(axis=0)  # prevalence per key

    for i in range(m):
        xi = M[:, i]
        for j in range(i, m):
            xj = M[:, j]
            # phi
            r = phi_corr_binary(xi, xj)
            phi[i, j] = phi[j, i] = r
            # lift = P(A&B) / (P(A)*P(B))
            pab = float((xi * xj).mean())
            denom = float(max(p[i] * p[j], 1e-12))
            lift_ij = pab / denom if denom > 0 else 1.0
            lift[i, j] = lift[j, i] = lift_ij

    return sorted_keys, phi, lift

st.subheader("🔗 Pre‑correlation across columns (drivers & relationships)")
prec_keys, prec_phi, prec_lift = precorrelate_keys(records, key_counts, max_keys=25, min_coverage=0.1)

if len(prec_keys) >= 2:
    # Show a small heatmap for |phi| correlations
    fig_corr, ax_corr = plt.subplots(figsize=(min(10, 0.5+0.35*len(prec_keys)), min(8, 0.5+0.35*len(prec_keys))))
    im = ax_corr.imshow(np.abs(prec_phi), cmap="Blues")
    ax_corr.set_xticks(range(len(prec_keys)))
    ax_corr.set_yticks(range(len(prec_keys)))
    ax_corr.set_xticklabels([k[:20] for k in prec_keys], rotation=90)
    ax_corr.set_yticklabels([k[:20] for k in prec_keys])
    ax_corr.set_title("Absolute key-to-key presence correlation (ϕ)")
    fig_corr.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
    st.pyplot(fig_corr, clear_figure=True)
else:
    st.info("Not enough recurring columns to compute a correlation view yet.")

# ==================================================
# RANK TARGETS: Actionable OR Dependent + Has Pre‑correlated Drivers
# ==================================================
@st.cache_data(show_spinner=False)
def dependency_scores_for_key(records, key: str, value_counter: Counter, topK_for_scoring: int = 10):
    """
    Build a quick dataset with 'key' as target (top-3 classes + 'Other'),
    then compute mean MI and accuracy lift over majority baseline using a shallow tree.
    """
    top_classes = [v for v, _ in value_counter.most_common(3)]
    df_k = build_dataset(records, target_key=key, top_classes=top_classes, topK=topK_for_scoring)

    if df_k.empty or df_k["label"].nunique() < 2:
        return 0.0, 0.0, 0

    feature_cols_k = [c for c in df_k.columns if c != "label"]
    X = df_k[feature_cols_k].values
    labels_k = sorted(df_k["label"].unique())
    y = df_k["label"].map({l: i for i, l in enumerate(labels_k)}).values

    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        return 0.0, 0.0, len(df_k)

    try:
        mi = mutual_info_classif(X, y, discrete_features=False, random_state=42)
        mean_mi = float(np.mean(mi)) if mi is not None and len(mi) else 0.0
    except Exception:
        mean_mi = 0.0

    majority = np.bincount(y).max() / max(1, len(y))
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42,
            stratify=y if min(np.bincount(y)) >= 2 else None
        )
        tmp_max_depth = int(min(8, max(3, np.log2(max(2, len(df_k))) + 1)))
        tmp_clf = DecisionTreeClassifier(max_depth=tmp_max_depth, random_state=42)
        tmp_clf.fit(X_train, y_train)
        acc = float((tmp_clf.predict(X_test) == y_test).mean())
        lift = max(0.0, acc - majority)
    except Exception:
        lift = 0.0

    return mean_mi, lift, len(df_k)

def count_pre_drivers_for_key(k: str, prec_keys, prec_phi, phi_threshold=0.12):
    """How many other keys show material correlation with target-key presence?"""
    if k not in prec_keys:
        return 0
    idx = prec_keys.index(k)
    row = prec_phi[idx, :]
    # exclude self, count others with |phi| above threshold
    return int((np.abs(row) > phi_threshold).sum() - 1)

def actionable_or_dependent_keys(
    records,
    key_counts: Counter,
    value_counts_by_key: dict,
    prec_keys,
    prec_phi,
    min_coverage: float = 0.2,
    min_mean_mi: float = 1e-3,
    min_acc_lift: float = 0.05,
    max_cardinality: int = 60,
    min_pre_drivers: int = 1,
    phi_threshold: float = 0.12
):
    n = len(records)
    out = []
    for k, c in key_counts.items():
        vc = value_counts_by_key[k]
        if len(vc) < 2:
            continue

        cover = c / max(1, n)
        is_act = is_actionable_target(k, vc)

        # cardinality screen (allow if actionable even if high-cardinality)
        if not is_act and len(vc) > max_cardinality:
            continue

        # basic coverage (relax if actionable)
        cov_ok = (cover >= min_coverage) or (is_act and cover >= 0.1)
        if not cov_ok:
            continue

        # require at least N pre-correlated drivers (based on presence phi)
        n_drivers = count_pre_drivers_for_key(k, prec_keys, prec_phi, phi_threshold=phi_threshold)
        if n_drivers < min_pre_drivers:
            # if strongly actionable by name/values, allow with zero drivers
            if not is_act:
                continue

        mean_mi, lift, n_rows = (0.0, 0.0, 0)
        if not is_act:  # if not actionable, verify dependency via MI/lift
            mean_mi, lift, n_rows = dependency_scores_for_key(records, k, vc)

        if is_act or (mean_mi >= min_mean_mi) or (lift >= min_acc_lift):
            out.append((k, is_act, cover, mean_mi, lift, n_rows, n_drivers))

    # sort: actionable first, then by drivers, then by lift, then MI, then coverage
    out.sort(key=lambda x: (not x[1], -x[6], -x[4], -x[3], -x[2]))
    return out

# ==================================================
# TARGET COLUMN SELECTION (Business-friendly)
# ==================================================
st.subheader("🎯 Choose the Business Outcome (Target)")

filtered_candidates = actionable_or_dependent_keys(
    records,
    key_counts=key_counts,
    value_counts_by_key=value_counts_by_key,
    prec_keys=prec_keys,
    prec_phi=prec_phi,
    min_coverage=0.2,
    min_mean_mi=1e-3,
    min_acc_lift=0.05,
    max_cardinality=60,
    min_pre_drivers=1,
    phi_threshold=0.12
)

def fallback_entropy_choice():
    n = len(records)
    candidates = []
    for k, c in key_counts.items():
        vc = value_counts_by_key[k]
        if len(vc) < 2:
            continue
        cover = c / max(1, n)
        score = (entropy(vc) * 0.7) + (cover * 0.3)
        candidates.append((k, score, cover))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    for k, score, cover in candidates:
        if cover >= 0.2:
            return k
    return candidates[0][0]

if filtered_candidates:
    auto_target_key = filtered_candidates[0][0]
else:
    auto_target_key = fallback_entropy_choice()

if not auto_target_key:
    st.error("No suitable target column found (need at least one column with 2+ distinct values).")
    st.stop()

if filtered_candidates:
    options = [k for (k, *_rest) in filtered_candidates]
else:
    st.warning(
        "No columns qualified as **actionable** or **dependent** with drivers. "
        "Falling back to entropy+coverage ranking."
    )
    # Show all eligible (2+ distinct values), sorted by entropy+coverage
    n = len(records)
    eligible = []
    for k, c in key_counts.items():
        vc = value_counts_by_key[k]
        if len(vc) < 2:
            continue
        cover = c / max(1, n)
        score = (entropy(vc) * 0.7) + (cover * 0.3)
        eligible.append((k, score))
    eligible.sort(key=lambda x: x[1], reverse=True)
    options = [k for k, _ in eligible]

# Place auto target first
if auto_target_key in options:
    options = [auto_target_key] + [k for k in options if k != auto_target_key]

target_key = st.selectbox(
    "Pick an **Outcome** column (shortlisted for business impact):",
    options=options,
    index=0,
    help="We shortlist outcome-like or dependent columns that show relationships with other fields."
)

# Explainer table (business reasons)
if filtered_candidates:
    st.markdown("**Why these columns are shown:**")
    explain_df = pd.DataFrame(
        [
            {
                "Outcome Column": k,
                "Actionable Name/Values?": "Yes" if is_act else "No",
                "Coverage": f"{cover:.0%}",
                "Mean Mutual Info": f"{mi:.4f}",
                "Accuracy Lift vs Majority": f"{lift:.1%}",
                "Rows Used (scoring)": nrows,
                "Pre‑correlated Drivers (#)": drivers
            }
            for (k, is_act, cover, mi, lift, nrows, drivers) in filtered_candidates
        ]
    )
    st.dataframe(explain_df, use_container_width=True)

# Show the top values for context
vc_target = value_counts_by_key[target_key]
st.write("Top outcome values:", [v for v, _ in vc_target.most_common(5)])

# Decide class set: top 3 values; others → "Other"
top_classes = [v for v, _ in vc_target.most_common(3)]

# ==================================================
# BUILD DATASET for chosen target
# ==================================================
st.subheader("🧱 Feature Construction")

per_column_topK = st.slider(
    "Per‑column top‑K values (one‑hot width)",
    min_value=3, max_value=30, value=10,
    help="Wider K captures more categorical variety; smaller K generalizes more."
)
df = build_dataset(records, target_key=target_key, top_classes=top_classes, topK=per_column_topK)

if df.empty or df["label"].nunique() < 2:
    st.error("Not enough labeled data after frequency labeling. Upload more records or try another outcome.")
    st.stop()

# Merge rare classes into "Other" to ensure >=2 samples/class
class_counts = df["label"].value_counts()
if class_counts.min() < 2:
    st.warning("Rare classes detected (<2 samples). Merging into 'Other' for stability.")
    rare = set(class_counts[class_counts < 2].index.tolist())
    df["label"] = df["label"].apply(lambda l: l if l not in rare else "Other")

st.markdown("**Training data preview:**")
st.dataframe(df.head(15), use_container_width=True)

# ==================================================
# TRAIN DECISION TREE (robust split)
# ==================================================
feature_cols = [c for c in df.columns if c != "label"]
X = df[feature_cols].values
labels = sorted(df["label"].unique())
label_to_int = {l: i for i, l in enumerate(labels)}
y = df["label"].map(label_to_int).values

# Auto-size hyperparams by dataset size
n_samples = len(df)
auto_max_depth = int(min(12, max(3, np.log2(max(2, n_samples))) + 2))
auto_test_size = 0.3

# Robust split (stratify only if all classes have >=2 samples)
stratify_param = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=auto_test_size, random_state=42, stratify=stratify_param
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=auto_test_size, random_state=42
    )

clf = DecisionTreeClassifier(max_depth=auto_max_depth, random_state=42)
clf.fit(X_train, y_train)

st.subheader("📋 Quality Check (Classification Report)")
st.code(classification_report(y_test, clf.predict(X_test), target_names=labels, digits=3), language="text")

# ==================================================
# BUSINESS-FRIENDLY TREE VISUALIZATION
# ==================================================
def tree_to_graphviz(clf, feature_names, class_names):
    dot = graphviz.Digraph()
    dot.attr('node', shape='box', style='rounded,filled', color='lightgrey', fontname='Helvetica')
    dot.attr('edge', fontname='Helvetica')

    rules = export_text(clf, feature_names=feature_names)
    lines = rules.strip().split("\n")

    node_id = 0
    stack = []

    for line in lines:
        depth = line.count("|   ")
        content = line.split("|---")[-1].strip()

        # Condition vs Leaf
        if "<=" in content or ">" in content:
            parts = content.split()
            # parts looks like: ['feature_name', '<=', 'threshold', 'class:', '...']
            feat = make_business_name(parts[0])
            threshold = parts[2]
            label = f"{feat} ≤ {threshold}"
        else:
            # Leaf lines usually end with "class: X"
            # Extract last token as class index
            try:
                class_idx = int(content.split()[-1])
                outcome = class_names[class_idx]
            except Exception:
                outcome = content
            label = f"Outcome: {outcome}"

        node_name = f"node{node_id}"
        dot.node(node_name, label)

        # Connect to parent with Yes/No edges based on depth transitions
        if stack:
            parent_depth, parent_name = stack[-1]
            if depth > parent_depth:
                dot.edge(parent_name, node_name, label="Yes")
            else:
                while stack and stack[-1][0] >= depth:
                    stack.pop()
                if stack:
                    st_parent = stack[-1][1]
                    dot.edge(st_parent, node_name, label="No")

        stack.append((depth, node_name))
        node_id += 1

    return dot, rules

st.subheader("🌳 Business Decision Flow")
dot, rules_text = tree_to_graphviz(clf, feature_cols, labels)
st.graphviz_chart(dot)

# Downloads: SVG (if available), DOT, Rules
st.subheader("⬇️ Download Decision Assets")
col_dl1, col_dl2, col_dl3 = st.columns(3)

with col_dl1:
    try:
        svg_bytes = dot.pipe(format="svg")
        st.download_button(
            "Download Tree (SVG)",
            data=svg_bytes,
            file_name="decision_tree.svg",
            mime="image/svg+xml"
        )
    except Exception:
        st.info("SVG export not available in this environment. Use DOT download instead.")

with col_dl2:
    st.download_button(
        "Download Tree (DOT)",
        data=dot.source,
        file_name="decision_tree.dot",
        mime="text/vnd.graphviz"
    )

with col_dl3:
    st.download_button(
        "Download Rules (TXT)",
        data=rules_text,
        file_name="decision_tree_rules.txt",
        mime="text/plain"
    )

# ==================================================
# FEATURE IMPORTANCE (business-friendly names) + CSV
# ==================================================
st.subheader("🏷️ What drives the decision? (Feature Importance)")
importances = clf.feature_importances_
order = np.argsort(importances)[::-1]
topN = min(20, len(order))

fig_imp, ax_imp = plt.subplots(figsize=(6, max(3, topN * 0.35)))
ax_imp.barh(
    [make_business_name(feature_cols[i]) for i in order[:topN]][::-1],
    importances[order[:topN]][::-1],
    color="#4B9CD3"
)
ax_imp.set_xlabel("Importance")
st.pyplot(fig_imp, clear_figure=True)

# Download importance CSV
fi_df = pd.DataFrame({
    "Feature": [make_business_name(feature_cols[i]) for i in order],
    "Importance": importances[order]
})
st.download_button(
    "Download Feature Importance (CSV)",
    data=fi_df.to_csv(index=False),
    file_name="feature_importance.csv",
    mime="text/csv"
)

# ==================================================
# PREDICTIONS + BUSINESS ACTION MAPPING
# ==================================================
st.subheader("📌 Apply to current data")

df_pred = df.copy()
pred_int = clf.predict(df_pred[feature_cols].values)
pred_labels = [labels[i] for i in pred_int]
df_pred["pred_label"] = pred_labels

st.markdown("#### Map predicted outcomes to business actions")
actions = ["Allocate Resources", "Review Allocation", "Release Capacity"]

label_action_map = {}
for lab in labels:
    default_choice = default_action_for_label(lab)
    label_action_map[lab] = st.selectbox(
        f"Action for outcome '{lab}':",
        actions,
        index=actions.index(default_choice) if default_choice in actions else 1
    )

df_pred["business_action"] = df_pred["pred_label"].map(label_action_map)

st.dataframe(df_pred.head(20), use_container_width=True)

# Summary & Downloads
st.markdown("**Summary by predicted outcome:**")
pred_summary = df_pred["pred_label"].value_counts().rename_axis("outcome").reset_index(name="count")
st.dataframe(pred_summary, use_container_width=True)

st.markdown("**Summary by business action:**")
action_summary = df_pred["business_action"].value_counts().rename_axis("action").reset_index(name="count")
st.dataframe(action_summary, use_container_width=True)

st.download_button(
    "Download Predictions (CSV)",
    data=df_pred.to_csv(index=False),
    file_name="predictions_with_actions.csv",
    mime="text/csv"
)
