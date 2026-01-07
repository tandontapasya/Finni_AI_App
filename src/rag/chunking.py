"""
Text chunking utility for splitting documents into overlapping segments for RAG workflows.
"""
def chunk_text(text: str, chunk_size: int = 450, overlap: int = 50):
    """
    Splits long documents into overlapping chunks.
    """
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # Overlap ensures semantic continuity

    return chunks
