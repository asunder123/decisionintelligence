
import pandas as pd
from io import BytesIO
import streamlit as st

def read_uploaded_file(uploaded_file) -> pd.DataFrame | None:
    try:
        name = uploaded_file.name.lower()
        bio = BytesIO(uploaded_file.getvalue())
        if name.endswith(".csv"):
            return pd.read_csv(bio)
        elif name.endswith(".xlsx"):
            sheets = pd.read_excel(bio, sheet_name=None, engine="openpyxl")
            return pd.concat(sheets.values(), ignore_index=True)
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
