"""Run directories and the environment record written with every run."""
import json
import platform
import subprocess
import sys
import time
from importlib import metadata

from tlqr import paths
from tlqr.corpus import load_sources, sha256_bytes, sha256_text, text_path

PACKAGES = ["numpy", "pandas", "torch", "transformers", "sentence-transformers", "snowballstemmer", "pymupdf",
            "matplotlib"]


def run_dir(tag: str):
    return paths.RESULTS / f"m2_{tag}"


def figures_dir(tag: str):
    return paths.FIGURES / f"m2_{tag}"


def next_tag() -> str:
    """First vN with no results/m2_vN directory."""
    n = 1
    while run_dir(f"v{n}").exists():
        n += 1
    return f"v{n}"


def git_commit() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD") or None,
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except OSError:
        return {"commit": None, "dirty": None}


def environment(device: str) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
            "platform": platform.platform(), "device": device, "packages": versions, "git": git_commit()}


def data_fingerprint() -> dict:
    """Checksums of the corpus text and the question / rewrite files a run used."""
    corpus = []
    for src in load_sources():
        got = sha256_text(text_path(src["id"]).read_text(encoding="utf-8"))
        corpus.append({"id": src["id"], "clean_text_sha256": got,
                       "matches_sources_json": got == src["clean_text_sha256"]})
    files = {p.relative_to(paths.ROOT).as_posix(): sha256_bytes(p.read_bytes())
             for p in (paths.DEV, paths.ABSTENTION, paths.REWRITES_DEV)}
    return {"corpus": corpus, "files": files}


def write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_text(path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
