"""Fixed-size word chunks with overlap, cut per document."""


def chunk_words(text: str, size: int, overlap: int = 0) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_corpus(texts: dict[str, str], size: int = 192, overlap: int = 48) -> list[dict]:
    """Chunk every document separately, in dict order, so no chunk mixes two documents."""
    return [{"id": n, "doc": doc, "text": c}
            for n, (doc, c) in enumerate((doc, c) for doc, t in texts.items() for c in chunk_words(t, size, overlap))]
