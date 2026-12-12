"""STEP 3: Convert each row into one searchable text 'document'."""
import pandas as pd


def build_documents(df: pd.DataFrame) -> list[dict]:
    docs = []
    for i, row in df.iterrows():
        docs.append({
            "id": int(i),                       # reference to original record
            "category": row.get("Category", ""),
            "question": row["Question"],
            "answer": row["Answer"],
            "text": f"Question: {row['Question']} Answer: {row['Answer']}",
        })
    return docs
