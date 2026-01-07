"""
RAGRetriever: Retrieves relevant documents from the vector store for RAG workflows.
"""
from typing import List, Dict, Any

from src.core.logger import logger
from src.core.config import CONFIG
from src.rag.vectorstore import FaissVectorStore


class RAGRetriever:

    def __init__(self, store: FaissVectorStore):
        self.store = store
        self.top_k = CONFIG["rag"]["top_k"]
        self.min_score = CONFIG["rag"]["min_relevance_score"]

    # -----------------------------------------------------
    # MAIN: return filtered docs as list of dicts
    # -----------------------------------------------------
    def get_context(self, query: str) -> List[Dict[str, Any]]:
        try:
            results = self.store.search(query, top_k=self.top_k)
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
            return []

        # results IS ALREADY list of dicts (vectorstore fixed!)
        filtered = [
            r for r in results
            if isinstance(r, dict) and r.get("score", 0) >= self.min_score
        ]

        return filtered

    # -----------------------------------------------------
    # FORMAT FOR LLM PROMPT
    # -----------------------------------------------------
    def to_prompt_block(self, docs: List[Dict[str, Any]]) -> str:
        """
        Converts context docs into a clean LLM prompt text block.
        """
        if not docs:
            return "No relevant educational documents found."

        lines = []
        for d in docs:
            lines.append(
                f"- {d['text']} (source: {d['source']}, relevance: {d['score']:.2f})"
            )

        return "\n".join(lines)
