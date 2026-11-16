"""Repository paths. Every script resolves files from here, so it can run from any working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
CORPUS_RAW = CORPUS / "raw"          # downloaded PDFs (git-ignored)
CORPUS_TEXT = CORPUS / "text"        # cleaned text (git-ignored, rebuilt by scripts/extract_corpus.py)
SOURCES = CORPUS / "sources.json"    # URLs and checksums
EVAL = DATA / "eval"
DEV = EVAL / "dev.jsonl"
ABSTENTION = EVAL / "abstention.jsonl"
REWRITES_DEV = DATA / "rewrites" / "gemini_teacher_dev.jsonl"
REFERENCE = ROOT / "reference"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
