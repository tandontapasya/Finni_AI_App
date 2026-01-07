"""
Vector store implementation using FAISS for document retrieval in RAG workflows.
"""
import os
import json
import numpy as np
from pathlib import Path

from orjson import orjson
from sentence_transformers import SentenceTransformer
import faiss
from typing import List
from src.rag.embeddings import get_embedding_model

from src.core.config import CONFIG

os.environ["TOKENIZERS_PARALLELISM"] = "false"

class Doc:
    def __init__(self, id: str, text: str, meta: dict):
        self.id = id
        self.text = text
        self.meta = meta


class FaissVectorStore:
    def __init__(self, persist_path: str):
        self.persist_path = Path(persist_path)

        self.index_file = self.persist_path / "index.faiss"
        self.docs_file = self.persist_path / "finance_docs.jsonl"

        self.index = None
        self.docs = []

    def _embed(self, text: str):
        model = get_embedding_model()
        return model.encode(text)

    def build(self, docs: List[Doc]):
        embeddings = [self._embed(d.text) for d in docs]
        embeddings = np.array(embeddings).astype("float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        self.persist_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))

        with open(self.docs_file, "w") as f:
            for d in docs:
                f.write(json.dumps({"id": d.id, "text": d.text, "meta": d.meta}) + "\n")

        self.docs = docs

    def load(self):
        if not self.index_file.exists():
            raise RuntimeError("FAISS index not found.")
        self.index = faiss.read_index(str(self.index_file))

        self.docs = []
        with open(self.docs_file, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                self.docs.append(Doc(obj["id"], obj["text"], obj["meta"]))

    def search(self, query: str, top_k: int = 4):
        if self.index is None:
            self.load()

        query_vec = self._embed(query).astype("float32")
        distances, indices = self.index.search(np.array([query_vec]), top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue

            doc = self.docs[idx]
            relevance = max(0.0, 1 - float(dist))

            results.append({
                "text": doc.text,
                "source": doc.meta.get("source", "unknown"),
                "score": relevance
            })

        return results

    def save(self):
        os.makedirs(self.persist_path, exist_ok=True)
        idx_path = os.path.join(self.persist_path, "index.faiss")
        docs_path = os.path.join(self.persist_path, "finance_docs.jsonl")
        faiss.write_index(self.index, idx_path)
        with open(docs_path, "wb") as f:
            for d in self.docs:
                f.write(orjson.dumps(d.dict()) + b"\n")
