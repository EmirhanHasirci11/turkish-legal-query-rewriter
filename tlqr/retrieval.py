"""BM25, dense (multilingual-e5-base) and hybrid (RRF) retrieval over word chunks.

Every method returns a ranked list of chunk ids, best first. Retrieval is deterministic: BM25 and RRF break
ties by corpus order, and the dense side is a fixed model applied without sampling.
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from tlqr.bm25 import BM25
from tlqr.fusion import rrf
from tlqr.textproc import tokenize

E5_MODEL = "intfloat/multilingual-e5-base"
E5_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"   # pinned Hugging Face commit


class Retriever:
    def __init__(self, chunks: list[dict], depth: int = 50, k_rrf: int = 60, device: str | None = None):
        """chunks: output of tlqr.chunking.chunk_corpus. depth: candidates each list passes to RRF."""
        self.chunks = chunks
        self.depth = depth
        self.k_rrf = k_rrf
        self.device = device
        self._bm25 = {}
        self._model = None
        self._vecs = None

    # BM25 -------------------------------------------------------------------------------------------
    def bm25_index(self, stem: str) -> BM25:
        if stem not in self._bm25:
            self._bm25[stem] = BM25([tokenize(c["text"], stem) for c in self.chunks])
        return self._bm25[stem]

    def bm25(self, query: str, stem: str, k: int) -> list[int]:
        return [i for i, _ in self.bm25_index(stem).search(tokenize(query, stem), k=k)]

    # dense ------------------------------------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(E5_MODEL, revision=E5_REVISION, device=self.device)
        return self._model

    @property
    def vecs(self) -> np.ndarray:
        if self._vecs is None:
            # e5 expects "passage: " / "query: " prefixes; normalized vectors, so a dot product is the cosine
            self._vecs = self.model.encode(["passage: " + c["text"] for c in self.chunks],
                                           normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return self._vecs

    def dense(self, query: str, k: int) -> list[int]:
        q = self.model.encode(["query: " + query], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.argsort(-(self.vecs @ q))[:k].tolist()

    # hybrid -----------------------------------------------------------------------------------------
    def hybrid(self, queries: list[str], stem: str, k: int) -> list[int]:
        """RRF over the dense and BM25 top-`depth` lists of every query (e.g. a question and its rewrite)."""
        lists = [ranked for q in queries for ranked in (self.dense(q, self.depth), self.bm25(q, stem, self.depth))]
        return rrf(lists, k=self.k_rrf, top=k)
