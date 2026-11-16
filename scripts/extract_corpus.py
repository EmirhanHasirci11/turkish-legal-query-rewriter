"""Clean the corpus PDFs in data/corpus/raw/ into plain text in data/corpus/text/.

Run: python scripts/extract_corpus.py

- Text is read with PyMuPDF block by block.
- Page numbers, running headers, footnotes and footnote markers are dropped by font size.
- Words hyphenated across line breaks are joined; paragraphs split across pages are merged.
- Covers, tables of contents, summary tables, bibliography and the amendment / staffing tables at the end of
  the legal texts are cut.
- Legal texts are restructured so every article starts on its own line with its title, and every clause "(1)"
  and item "a)" starts on a new line.
- Typographic ligatures become plain letters; Turkish characters and quotation marks are kept.

Each output is checked against clean_text_sha256 in data/corpus/sources.json; a mismatch is reported (and
written to data/corpus/text/extract_report.json), not fatal, so a changed official text can still be used.
"""
import collections
import json
import re
import unicodedata

import _bootstrap  # noqa: F401
import pymupdf

from tlqr import paths
from tlqr.corpus import load_sources, raw_path, sha256_text, text_path

# per-document cleaning settings
CLEAN = {
    "kvkk_kanun_6698": dict(skip_pages=[21], cut=[("(I) SAYILI CETVEL", None)],
                            min_ratio=0.95),  # amendment footnotes are 11pt, body text 12pt
    "yonetmelik_silme_yok_etme_anonim": dict(skip_pages=[], cut=[("Yönetmeliğin Yayımlandığı Resmî Gazete", None)]),
    "teblig_aydinlatma": dict(skip_pages=[], cut=[("Tebliğin Yayımlandığı Resmî Gazete", None)]),
    "rehber_veri_guvenligi": dict(skip_pages=None, cut=[("", "1.1. Amaç ve Dayanak"),
                                                        ("4.1. Teknik Tedbirler Özet Tablosu", None)]),
    "rehber_ozel_nitelikli": dict(skip_pages=None, min_ratio=0.95, cut=[("", "I. GİRİŞ")]),
}
LEGAL_KINDS = ("law", "regulation", "communique")

TOC_RE = re.compile(r"İÇİNDEKİLER")
PAGENUM_RE = re.compile(r"^\s*([0-9]{1,3}|[ivxlcdm]{1,6})\s*$", re.I)
RUNHEAD_RE = re.compile(r"^\s*\d{1,3}\s*\|\s*Özel Nitelikli Kişisel Verilerin İşlenmesine İlişkin Rehber\s*$")
LOWER = "a-zçğıöşü"
ORD = "BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU"


def body_size(doc) -> float:
    """Most common font size by character count: the body text size."""
    c = collections.Counter()
    for p in doc:
        for b in p.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    c[round(s["size"], 1)] += len(s["text"].strip())
    return c.most_common(1)[0][0]


def join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if not out:
            out = ln
        elif re.search(rf"[{LOWER}]-$", out) and re.match(rf"^[{LOWER}]", ln):
            out = out[:-1] + ln       # word hyphenated across a line break
        else:
            out = out + " " + ln
    return re.sub("[ \t\u2002\u00a0]+", " ", out).strip()   # space, tab, en space, no-break space


def legal_structure(t: str) -> str:
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\s+((?:%s) BÖLÜM)\s+" % ORD, r"\n\n\1\n", t)
    t = re.sub(r"(?<=[.:;\n])\s*([A-ZÇĞİÖŞÜ][^.\n]{2,160}?)\s+((?:GEÇİCİ |EK )?MADDE \d+)\s*[-\u2013]\s*",
               r"\n\n\1\n\2 - ", t)
    t = re.sub(r"(?<=[.:;)])\s+\((\d+)\)\s", r"\n(\1) ", t)
    t = re.sub(rf"(?<=[,;:.])\s+([{LOWER}]{{1,2}}\))\s", r"\n\1 ", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def extract(doc_id: str, kind: str) -> tuple[str, int]:
    cfg = CLEAN[doc_id]
    with pymupdf.open(raw_path(doc_id)) as doc:
        bs = body_size(doc)
        lo = cfg.get("min_ratio", 0.8)
        items = []  # [paragraph, is_heading]
        for i, p in enumerate(doc, start=1):
            if cfg["skip_pages"] and i in cfg["skip_pages"]:
                continue
            txt = p.get_text()
            if TOC_RE.search(txt) or txt.count("....") > 5:
                continue
            for b in p.get_text("dict")["blocks"]:
                lines, sizes, chars = [], 0.0, 0
                for line in b.get("lines", []):
                    spans = [s for s in line["spans"] if bs * lo <= s["size"] <= bs * 3]
                    t = "".join(s["text"] for s in spans)
                    for s in spans:
                        n = len(s["text"].strip())
                        sizes += s["size"] * n
                        chars += n
                    if t.strip():
                        lines.append(t)
                para = join_lines(lines)
                if (not para or PAGENUM_RE.match(para) or RUNHEAD_RE.match(para)
                        or re.search(r"\|\s*\d{1,3}$", para)):
                    continue
                heading = chars > 0 and (sizes / chars) > bs * 1.05
                items.append([para, heading])
        pages = doc.page_count

    merged = []
    for para, h in items:
        if merged and merged[-1][1] and re.match(rf"^[{LOWER}]", para):
            merged[-1][0] = join_lines([merged[-1][0], para])
            continue
        if merged and not h and not merged[-1][1]:
            prev = merged[-1][0]
            if re.match(rf"^[{LOWER}]", para) or not re.search(r"[.:;!?\u201d\"]$", prev):
                if re.search(rf"[{LOWER}]-$", prev) and re.match(rf"^[{LOWER}]", para):
                    merged[-1][0] = prev[:-1] + para
                else:
                    merged[-1][0] = join_lines([prev, para])
                continue
        merged.append([para, h])

    text = unicodedata.normalize("NFC", "\n\n".join(p for p, _ in merged))
    for a, b in {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl",
                 "\u00ad": "", "\u200b": ""}.items():
        text = text.replace(a, b)
    text = text.replace("\n\nürkiye Cumhuriyeti Anayasası", "\n\nTürkiye Cumhuriyeti Anayasası")  # drop cap
    for start, end in cfg.get("cut", []):
        a = text.find(start)
        b = text.find(end, a) if end else len(text)
        if a >= 0 and b >= 0:
            text = text[:a] + text[b:]
    if kind in LEGAL_KINDS:
        text = legal_structure(text)
    return text.strip() + "\n", pages


def main():
    paths.CORPUS_TEXT.mkdir(parents=True, exist_ok=True)
    report = []
    for src in load_sources():
        text, pages = extract(src["id"], src["kind"])
        text_path(src["id"]).write_text(text, encoding="utf-8", newline="\n")
        got = sha256_text(text)
        ok = got == src["clean_text_sha256"]
        report.append({"id": src["id"], "pages": pages, "words": len(text.split()), "chars": len(text),
                       "clean_text_sha256": got, "matches_sources_json": ok})
        print(f"{src['id']}: {pages} pages, {len(text.split())} words, "
              f"{'text checksum ok' if ok else 'TEXT DIFFERS from sources.json'}")
    (paths.CORPUS_TEXT / "extract_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"total: {sum(r['words'] for r in report)} words, {sum(r['pages'] for r in report)} pages")
    bad = [r["id"] for r in report if not r["matches_sources_json"]]
    if bad:
        print(f"WARNING: cleaned text differs from data/corpus/sources.json for {bad}")


if __name__ == "__main__":
    main()
