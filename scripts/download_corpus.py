"""Download the five corpus PDFs into data/corpus/raw/ and check them against data/corpus/sources.json.

Run: python scripts/download_corpus.py [--force] [--strict]

A file already on disk is kept if it passes its check (use --force to download again).
If a document no longer matches its checksum (the official text was changed), the new version is kept and the
difference is reported in data/corpus/raw/download_report.json; --strict exits with an error instead.
"""
import argparse
import json
import sys
import time

import _bootstrap  # noqa: F401
import requests

from tlqr import paths
from tlqr.corpus import load_sources, pdf_text, raw_path, sha256_bytes, sha256_text

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; corpus-download)"}


def check(doc: dict, path) -> dict:
    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        return {"ok": False, "reason": "not a PDF (the server returned something else)"}
    got_text = sha256_text(pdf_text(path))
    if doc["check"] == "bytes":
        got = sha256_bytes(data)
        ok = got == doc["sha256"]
        return {"ok": ok, "check": "bytes", "expected": doc["sha256"], "got": got,
                "pdf_text_matches": got_text == doc["pdf_text_sha256"]}
    ok = got_text == doc["pdf_text_sha256"]
    return {"ok": ok, "check": "pdf_text", "expected": doc["pdf_text_sha256"], "got": got_text}


def download(url: str, dest) -> None:
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except requests.RequestException as e:
            if attempt == 2:
                raise
            print(f"  retry after error: {e}")
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download again even if a valid file exists")
    parser.add_argument("--strict", action="store_true", help="exit with an error on any checksum mismatch")
    args = parser.parse_args()

    paths.CORPUS_RAW.mkdir(parents=True, exist_ok=True)
    report = []
    for doc in load_sources():
        path = raw_path(doc["id"])
        if path.exists() and not args.force and check(doc, path)["ok"]:
            print(f"{doc['id']}: present, checksum ok")
            report.append({"id": doc["id"], "status": "present", "ok": True})
            continue
        print(f"{doc['id']}: downloading {doc['url']}")
        download(doc["url"], path)
        result = check(doc, path)
        status = "ok" if result["ok"] else "CHECKSUM MISMATCH: the official text has changed; continuing with the new version"
        print(f"  {result.get('check', '')} checksum {status}")
        report.append({"id": doc["id"], "status": "downloaded", "url": doc["url"], "bytes": path.stat().st_size,
                       "date": time.strftime("%Y-%m-%d"), **result})

    (paths.CORPUS_RAW / "download_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    bad = [r["id"] for r in report if not r["ok"]]
    if bad:
        print(f"WARNING: {len(bad)} document(s) differ from data/corpus/sources.json: {bad}")
        if args.strict:
            sys.exit(1)
    else:
        print("all 5 documents match data/corpus/sources.json")


if __name__ == "__main__":
    main()
