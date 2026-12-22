"""DPO data (docs/dpo_rule.md): the chunk pool, the rank of a source chunk, the filters and the pairing."""
import re

from tlqr.fusion import rrf
from tlqr.metrics import norm

STEM = "snowball"
MAX_PAIRS, CHOSEN_MAX, REJECTED_MIN, RELAXED_GAP = 2, 5, 10, 5

# time units after a number word ("üç ay", "otuz gün")
_NUM = ("bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş seksen doksan yüz bin").split()
_UNIT = r"(?:saat|gün|hafta|ay|yıl|sene|iş\s+günü)"
_NUM_UNIT = re.compile(rf"\b(?:{'|'.join(_NUM)})(?:\s+(?:{'|'.join(_NUM)}))*\s+{_UNIT}", re.I)
# interrogative endings are checked first: "zorunlu mudur", "nelerdir", "nasıldır"
_QUESTION_END = re.compile(r"\b(?:m[ıiuü]\w*|ne\w*|hangi\w*|nasıl\w*|kim\w*|kaç\w*)$", re.I)
# finite endings; plural nouns ("riskler") and possessive nouns ("tespiti", "şartı") must not match, so the plain past
# tense (-dı / -ti) is left out and the aorist (-ir, -ar) is only accepted without -ler / -lar
_STATEMENT_END = re.compile(r"(?:(?:[dt][ıiuü]r|yor|m[ae]z|m[ae]l[ıi]|[ae]c[ae]k|m[ıiuü]ş)(?:l[ae]r)?|[ıiuü]r|(?<!l)[ae]r)$", re.I)
_NOT_VERBS = {"tedbir", "karar", "zarar", "yer", "diğer", "haber", "eser", "ihtar", "unsur", "tür", "itibar", "sır"}


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def new_number(question: str, rewrite: str) -> bool:
    digits = lambda s: set(re.findall(r"\d+", s))  # noqa: E731
    words = lambda s: {" ".join(m.group(0).split()) for m in _NUM_UNIT.finditer(tr_lower(s))}  # noqa: E731
    return bool(digits(rewrite) - digits(question) or words(rewrite) - words(question))


def answers(rewrite: str) -> bool:
    text = tr_lower(norm(rewrite))
    if re.match(r"(?:evet|hayır)\b", text):
        return True
    for s in re.findall(r"[^.?!]+[.?!]*", text):
        body = s.rstrip(".?! \"'”)")
        if not body or "?" in s[len(body):]:
            continue
        last = body.split()[-1]
        if not _QUESTION_END.search(last) and last not in _NOT_VERBS and _STATEMENT_END.search(last):
            return True
    return False


def allowed_as_chosen(question: str, sample: dict) -> bool:
    r = sample["rewrite"]
    return bool(r) and not sample["truncated"] and not new_number(question, r) and not answers(r)


def neighbours(pool: list[dict]) -> dict[str, set[int]]:
    """chunk_id -> pool indexes that count as that chunk: itself and the chunks before and after it in its document."""
    at = {(c["doc"], c["n"]): i for i, c in enumerate(pool)}
    return {c["chunk_id"]: {at[k] for k in ((c["doc"], c["n"] + d) for d in (-1, 0, 1)) if k in at} for c in pool}


class SourceRanker:
    """Rank of a question's source chunk in Retriever.hybrid([question, rewrite]); question lists are cached."""

    def __init__(self, retriever, pool):
        self.r, self.ok, self._cache = retriever, neighbours(pool), {}

    def _lists(self, q):
        if q not in self._cache:
            self._cache[q] = (self.r.dense(q, self.r.depth), self.r.bm25(q, STEM, self.r.depth))
        return self._cache[q]

    def rank(self, chunk_id: str, question: str, rewrite: str | None) -> tuple[int, bool]:
        """(rank, found); not found is one below the end of the fused list."""
        queries = [question] + ([rewrite] if rewrite else [])
        fused = rrf([x for q in queries for x in self._lists(q)], k=self.r.k_rrf, top=len(self.r.chunks))
        for n, i in enumerate(fused, 1):
            if i in self.ok[chunk_id]:
                return n, True
        return len(fused) + 1, False


def make_pairs(question: str, samples: list[dict], relaxed: bool = False) -> list[tuple[dict, dict]]:
    """(chosen, rejected) samples; each sample has k, rewrite, truncated, rank, found."""
    uniq = list({s["rewrite"]: s for s in sorted(samples, key=lambda s: -s["k"])}.values())   # lowest k kept
    best = sorted((s for s in uniq if allowed_as_chosen(question, s)), key=lambda s: (s["rank"], s["k"]))
    worst = sorted((s for s in uniq if s["rewrite"]), key=lambda s: (-s["rank"], s["k"]))
    if not relaxed:
        best = [s for s in best if s["found"] and s["rank"] <= CHOSEN_MAX]
        worst = [s for s in worst if not s["found"] or s["rank"] > REJECTED_MIN]
    return [(c, r) for c, r in zip(best[:MAX_PAIRS], worst[:MAX_PAIRS])
            if not relaxed or r["rank"] - c["rank"] >= RELAXED_GAP]


def source_recall(ranker: SourceRanker, pairs: list[dict], rewrites: dict[str, str] | None, k: int = 5) -> float:
    """Share of the questions whose source chunk (or its neighbour) is in the top k; used to choose the epoch."""
    hits = 0
    for p in pairs:
        rank, found = ranker.rank(p["chunk_id"], p["question"], rewrites[p["qid"]] if rewrites else None)
        hits += found and rank <= k
    return hits / len(pairs)


def choose_epoch(recall: dict[int, float]) -> int:
    """Highest validation recall; a tie goes to the earlier epoch."""
    return min(recall, key=lambda e: (-recall[e], e))
