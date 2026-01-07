"""
Embeddings utility: Loads and provides access to the sentence transformer embedding model for RAG.
"""
from sentence_transformers import SentenceTransformer
from src.core.config import CONFIG

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            CONFIG["rag"]["embed_model"],
            device="cpu"
        )
    return _embedding_model
