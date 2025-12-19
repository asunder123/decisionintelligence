
from pathlib import Path
import json

DATA_DIR = Path("data_store")
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA_DIR / "staffing_data.json"
CONTEXTS_FILE = DATA_DIR / "contexts.json"

def load_raw():
    return json.loads(RAW_FILE.read_text(encoding="utf-8")) if RAW_FILE.exists() else []

def save_raw(records):
    RAW_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")

def load_contexts():
    return json.loads(CONTEXTS_FILE.read_text(encoding="utf-8")) if CONTEXTS_FILE.exists() else []

def save_contexts(contexts):
    unique = sorted(set(contexts))
    CONTEXTS_FILE.write_text(json.dumps(unique, indent=2), encoding="utf-8")
