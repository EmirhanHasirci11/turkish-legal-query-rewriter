"""Prompts of the answer evaluation. The answering part is copied from kvkk-rag (scripts/answer.py, prompt v1)."""
from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.metrics import facts
from tlqr.sections import chunk_sections

NO_INFO = "Bu konuda verilen metinlerde bilgi yok."
TOP_K = 5
SYSTEMS = {"pipe-none": "no rewrite", "pipe-teacher": "teacher", "pipe-student": "student v2 Q6_K"}


def prompt_file(name: str) -> str:
    return (paths.DATA / "prompts" / name).read_text(encoding="utf-8")


def labelled_chunks(texts: dict[str, str], size: int, overlap: int) -> list[dict]:
    meta = [m for t in texts.values() for m in chunk_sections(t, size, overlap)]
    return [{**c, **m} for c, m in zip(chunk_corpus(texts, size, overlap), meta, strict=True)]


def chunk_header(i: int, c: dict) -> str:
    start = c["section"] or "başlık öncesi"
    covered = ", ".join(c["sections"]) or "-"
    return f"[Metin {i}] belge: {c['doc']} | başladığı yer: {start} | kapsadığı madde/bölümler: {covered}"


def chunk_block(chunks: list[dict]) -> str:
    return "Metinler:\n\n" + "\n\n".join(f"{chunk_header(i, c)}\n{c['text']}" for i, c in enumerate(chunks, 1))


def build_prompt(question: str, chunks: list[dict]) -> str:
    return chunk_block(chunks) + f"\n\nSoru: {question}"


def evidence_text(q: dict) -> str:
    return " | ".join(" / ".join(alts) for alts in facts(q))


def judge_prompt(q: dict, chunks: list[dict], answer: str) -> str:
    return (f"Soru: {q['question']}\n\nReferans kanıt (\" / \" ile ayrılanlar aynı bilginin kabul edilen seçenekleridir):\n"
            f"{evidence_text(q)}\n\n{chunk_block(chunks)}\n\nDeğerlendirilecek cevap:\n<cevap>\n{answer.strip()}\n</cevap>")


def says_no_info(answer: str) -> bool:
    return NO_INFO.rstrip(".").casefold() in answer.casefold()


def only_no_info(answer: str) -> bool:
    return " ".join(answer.split()).strip(" .\"").casefold() == NO_INFO.rstrip(".").casefold()
