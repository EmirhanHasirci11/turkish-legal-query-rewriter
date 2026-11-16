"""The M2 experiments. Every experiment ranks the top 30 chunks (192-word chunks, 48-word overlap) for each
development question; Recall@1/3/5/10/30 is computed from that ranking."""
from tlqr.retrieval import Retriever

SEED = 42
CHUNK_SIZE, CHUNK_OVERLAP = 192, 48
TOP = 30          # ranking length = largest k
DEPTH = 50        # candidates each list passes to RRF
K_RRF = 60
DETERMINISTIC = "Deterministic retrieval: seed 42 is fixed but has no effect."

EXPERIMENTS = [
    dict(id="E-01", short="BM25", kind="bm25", stem="none", rewrite=False,
         model="BM25", config="k1=1.5, b=0.75; no stemming",
         note="Lexical baseline."),
    dict(id="E-02", short="BM25 + stem", kind="bm25", stem="snowball", rewrite=False,
         model="BM25", config="k1=1.5, b=0.75; Turkish Snowball stemmer",
         note="E-01 with stemming."),
    dict(id="E-03", short="e5", kind="dense", stem=None, rewrite=False,
         model="multilingual-e5-base", config="cosine; 'query: ' / 'passage: ' prefixes",
         note="Dense baseline."),
    dict(id="E-04", short="hybrid", kind="hybrid", stem="snowball", rewrite=False,
         model="BM25 (Snowball) + e5", config=f"RRF k={K_RRF}; top-{DEPTH} per list",
         note="Hybrid of E-02 and E-03."),
    dict(id="E-05", short="hybrid + rewrite", kind="hybrid", stem="snowball", rewrite=True,
         model="BM25 (Snowball) + e5 + Gemini rewrite",
         config=f"RRF k={K_RRF} over 4 lists (question and rewrite, each BM25 + e5); top-{DEPTH} per list",
         note="E-04 plus the cached Gemini teacher rewrite (no API call)."),
]
BY_ID = {e["id"]: e for e in EXPERIMENTS}


def rank(exp: dict, retriever: Retriever, question: str, rewrite: str | None = None, top: int = TOP) -> list[int]:
    """Top `top` chunk ids for one question under one experiment."""
    if exp["kind"] == "bm25":
        return retriever.bm25(question, exp["stem"], top)
    if exp["kind"] == "dense":
        return retriever.dense(question, top)
    if exp["rewrite"] and not rewrite:
        raise ValueError(f"{exp['id']} needs the cached rewrite")
    queries = [question, rewrite] if exp["rewrite"] else [question]
    return retriever.hybrid(queries, exp["stem"], top)
