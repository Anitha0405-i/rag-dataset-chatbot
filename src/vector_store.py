"""STEP 5: Store embeddings in a FAISS index and save to disk for reuse."""
import json
from pathlib import Path
import faiss

INDEX_DIR = Path(__file__).resolve().parent.parent / "index"
INDEX_FILE = INDEX_DIR / "faiss.index"
DOCS_FILE = INDEX_DIR / "docs.json"


def index_exists() -> bool:
    return INDEX_FILE.exists() and DOCS_FILE.exists()


def build_index(embeddings, docs):
    INDEX_DIR.mkdir(exist_ok=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])   # dimension must match embeddings
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_FILE))
    DOCS_FILE.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    return index, docs


def load_index():
    index = faiss.read_index(str(INDEX_FILE))
    docs = json.loads(DOCS_FILE.read_text(encoding="utf-8"))
    return index, docs
