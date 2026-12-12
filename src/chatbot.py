"""Grounded answering: retrieve -> threshold check -> LLM -> answer."""
from .retriever import Retriever
from .llm import generate_answer, FALLBACK


class RAGChatbot:
    def __init__(self, retriever=None):
        self.retriever = retriever or Retriever()

    def ask(self, question: str, provider: str = "Groq", model: str = None) -> dict:
        question = question.strip()
        if not question:
            return {"answer": "Please type a question.", "sources": [], "error": None}

        try:
            sources = self.retriever.retrieve(question)
        except Exception as e:
            return {"answer": "Sorry, the search service failed. Please try again.",
                    "sources": [], "error": f"Retrieval error: {e}"}

        if not sources:                       # Guard 1: nothing relevant -> no LLM call
            return {"answer": FALLBACK, "sources": [], "error": None}

        try:                                  # Guard 2: LLM answers from context only
            answer = generate_answer(question, sources, provider, model)
        except Exception as e:
            return {"answer": "Sorry, the answer service failed. Please try again.",
                    "sources": sources, "error": f"LLM/API error: {e}"}
        return {"answer": answer, "sources": sources, "error": None}