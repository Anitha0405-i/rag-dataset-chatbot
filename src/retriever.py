"""Find the most relevant records for a question (top-k + similarity threshold)."""
from pathlib import Path
import faiss
from .data_loader import load_dataset, clean_dataframe
from .preprocessing import build_documents
from .embeddings import embed_texts
from .vector_store import index_exists, build_index, load_index

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
TOP_K = 3
SIMILARITY_THRESHOLD = 0.35   # below this = "not relevant". Tune after testing.


class Retriever:
    def __init__(self, data_path=DATA_PATH, df=None):
        if df is not None:
            # Uploaded dataset: build the index in memory only (never overwrites the saved one)
            docs = build_documents(clean_dataframe(df))
            if not docs:
                raise ValueError("The uploaded dataset has no usable Question/Answer rows.")
            embs = embed_texts([d["text"] for d in docs])
            self.index = faiss.IndexFlatIP(embs.shape[1])
            self.index.add(embs)
            self.docs = docs
        elif index_exists():
            self.index, self.docs = load_index()          # reuse saved embeddings
        else:
            docs = build_documents(load_dataset(str(data_path)))
            embs = embed_texts([d["text"] for d in docs])
            self.index, self.docs = build_index(embs, docs)
            print("[retriever] Index built and saved.")

    def retrieve(self, query: str, k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD):
        q = embed_texts([query])
        scores, ids = self.index.search(q, min(k, len(self.docs)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            if float(score) >= threshold:
                results.append({**self.docs[idx], "score": round(float(score), 3)})
        return results