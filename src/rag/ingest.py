import json
"""
Module for ingesting documents into a FAISS vector store.

Provides functions to load JSONL documents, chunk them, and build a vector index for retrieval-augmented generation (RAG) workflows.
"""

from pathlib import Path
from src.rag.chunking import chunk_text
from typing import List, Dict, Any
from src.rag.vectorstore import FaissVectorStore
from src.core.logger import logger
from src.core.config import CONFIG
from src.rag.vectorstore import Doc

def load_jsonl(path: str):
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """
    Load a JSONL file and return a list of document objects.

    Args:
        path (str): Path to the JSONL file.

    Returns:
        List[Dict[str, Any]]: List of parsed JSON objects.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(obj)
    return docs


def ingest_from_json(json_path: str, persist_path: str) -> None:
    """
    Ingest documents from a JSONL file, chunk them, and build a FAISS vector index.

    Args:
        json_path (str): Path to the input JSONL file.
        persist_path (str): Path to persist the FAISS index.
    """
    json_path = Path(json_path)
    assert json_path.exists(), f"File not found: {json_path}"

    items = load_jsonl(json_path)
    all_chunks = []

    chunk_size = CONFIG["rag"]["chunk_size"]
    chunk_overlap = CONFIG["rag"]["chunk_overlap"]

    logger.info(f"Loaded {len(items)} documents; beginning chunking...")

    for idx, item in enumerate(items):
        text = item["text"]
        meta = item.get("meta", {})

        chunks = chunk_text(text, chunk_size, chunk_overlap)

        for j, chunk in enumerate(chunks):
            all_chunks.append(
                Doc(
                    id=f"{idx}-{j}",
                    text=chunk,
                    meta=meta
                )
            )

    logger.info(f"Generated {len(all_chunks)} total document chunks")

    vs = FaissVectorStore(persist_path=persist_path)
    vs.build(all_chunks)

    logger.info(f"FAISS index built successfully at: {persist_path}")
