"""Corpus sources and checksums (data/corpus/sources.json)."""
import hashlib
import json
from pathlib import Path

from tlqr import paths


def load_sources() -> list[dict]:
    return json.loads(paths.SOURCES.read_text(encoding="utf-8"))["documents"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def pdf_text(path: Path) -> str:
    """Concatenated page text of a PDF (PyMuPDF), the input of pdf_text_sha256."""
    import pymupdf
    with pymupdf.open(path) as doc:
        return "".join(page.get_text() for page in doc)


def raw_path(doc_id: str) -> Path:
    return paths.CORPUS_RAW / f"{doc_id}.pdf"


def text_path(doc_id: str) -> Path:
    return paths.CORPUS_TEXT / f"{doc_id}.txt"
