
"""
RetrieverManager: Central registry for RAG retrievers and FAISS index management.
"""

from typing import Dict
from src.rag.vectorstore import FaissVectorStore
from src.rag.retriever import RAGRetriever
from src.core.logger import logger


class RetrieverManager:
    """
    Central registry for all RAG retrievers.
    Loads FAISS indexes once and shares retrievers across agents.
    """

    def __init__(self):
        self._retrievers: Dict[str, RAGRetriever] = {}

    def register(self, name: str, index_path: str):
        """
        Register a retriever for a domain.
        Example names: 'finance', 'tax'
        """
        try:
            store = FaissVectorStore(persist_path=index_path)
            retriever = RAGRetriever(store)
            self._retrievers[name] = retriever
            logger.info("Registered RAG retriever: %s → %s", name, index_path)
        except Exception as e:
            logger.warning("Failed to register retriever %s: %s", name, e)

    def get(self, name: str) -> RAGRetriever | None:
        """
        Retrieve a registered retriever by name.
        """
        return self._retrievers.get(name)
