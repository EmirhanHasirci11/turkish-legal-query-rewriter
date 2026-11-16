"""Loading the corpus, the question sets and the cached rewrites."""
import json
from pathlib import Path

from tlqr import paths

# raw type labels in the question files -> English names used in tables and figures
TYPE_NAMES = {"paraphrase": "paraphrase", "senaryo": "scenario", "dogrudan": "direct", "coklu": "multi-fact",
              "abstention": "abstention"}


def read_jsonl(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_dev() -> list[dict]:
    return read_jsonl(paths.DEV)


def load_abstention() -> list[dict]:
    return read_jsonl(paths.ABSTENTION)


def load_rewrites(path: Path = paths.REWRITES_DEV) -> dict[str, str]:
    """Question id -> cached Gemini teacher rewrite. Read from disk only; no LLM is called anywhere in M2."""
    return {r["id"]: r["rewrite"] for r in read_jsonl(path)}


def load_corpus(text_dir: Path = paths.CORPUS_TEXT) -> dict[str, str]:
    """Document id -> cleaned text, in sorted id order (chunk ids, and so RRF tie-breaks, depend on this order)."""
    files = sorted(Path(text_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no corpus text in {text_dir}; run scripts/download_corpus.py and "
                                "scripts/extract_corpus.py first")
    return {p.stem: p.read_text(encoding="utf-8") for p in files}
