# Beginner Guide: How This RAG Project Works (read this first)

## The big idea in 30 seconds
An LLM alone makes things up. RAG fixes this: **find the right facts first, then let the LLM write the answer using only those facts.**

```
Question -> embed -> search FAISS -> top 3 records -> score >= threshold?
                                          no  -> "I could not find this information..."
                                          yes -> LLM (context only) -> answer
```

## What each file does (and why)
| File | Step | Purpose |
|---|---|---|
| data/college_faq.csv | 2 | The only knowledge the bot is allowed to use |
| src/data_loader.py | 2 | Reads CSV with Pandas, removes empty rows and duplicates |
| src/preprocessing.py | 3 | Turns each row into one text: "Question: ... Answer: ..." |
| src/embeddings.py | 4 | Converts text to numbers (vectors) so *meaning* can be compared. "courses" and "programs" end up close together |
| src/vector_store.py | 5 | FAISS = fast similarity search over vectors; saved in index/ so it isn't recomputed |
| src/retriever.py | 6 | Embeds the question, gets top-3 records, drops weak ones (threshold 0.35) |
| src/llm.py | 7 | Sends context + question to Groq with strict rules |
| src/chatbot.py | 8 | Combines everything; two safety guards against hallucination |
| app.py | 9 | Streamlit chat UI |
| run_tests.py | 10 | Runs 13 questions and writes test_report.md |

## Key terms
- **Embedding**: a list of numbers representing the meaning of text.
- **Cosine similarity**: how similar two meanings are (0 to 1). Higher = more related.
- **Top-k**: how many records to fetch (3).
- **Threshold**: minimum similarity to count as relevant (0.35). Too low -> irrelevant junk gets through; too high -> valid questions rejected. Tune it using test results.
- **Hallucination**: LLM inventing facts. Prevented by (1) threshold guard, (2) prompt "answer only from context", (3) temperature 0.

## Interview-ready answers
- *Why normalize embeddings?* So inner product equals cosine similarity.
- *Why does "hostel fee" need the LLM guard?* Retrieval finds the hostel *facilities* record (related, so it passes the threshold), but the fee isn't in it. The prompt makes the LLM refuse.
- *Why save the index?* Avoid re-embedding the dataset on every run.
- *Why .env?* Keep API keys out of GitHub.
