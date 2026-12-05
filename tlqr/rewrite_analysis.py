"""Rule-based checks of a rewrite against its question (M3 rewrite-quality analysis). No model, no LLM.

The teacher prompt says: do not answer, only rewrite; add no number, period, amount, article number or fact that
is not in the question. These functions flag rewrites that break those rules. They are heuristics, so every
flagged rewrite is listed in the analysis for a reader to check by hand.

  numbers_added    numbers in the rewrite that are not in the question (list markers "1. ...", "2) ..." are not
                   counted): digits, and Turkish number words
                   (iki, üç, ..., yüz, bin). "bir" ("a"), "on" and "altı" are left out (they are also ordinary words).
                   "6698" (the Law's number, as in "6698 sayılı Kanun") is reported separately: it names the law
                   rather than adding a fact.
  duration_added   a number (digit or word) followed by a time unit (gün, hafta, ay, yıl, saat, dakika, iş günü),
                   when that number + unit is not in the question
  article_added    an article / clause reference (madde, fıkra, bent + a number) that is not in the question
  echoes_prompt    the rewrite repeats a sentence of the rewrite prompt ("Soruyu cevaplama, sadece yeniden yaz.")
  answer_like      the rewrite is a statement, not a question or a search phrase: it announces an answer
                   ("sorusunun cevabı", "cevabı şöyledir", "cevabı:"), or it has no question mark, no interrogative word or particle,
                   and ends in a Turkish finite predicate (-dır/-dir/..., -ir/-ır/..., -er/-ar but not the plural
                   -ler/-lar, gerekir, zorundadır, ...), e.g. "Açık rıza, ... ifade eder."
"""
import re

from tlqr.textproc import tr_lower

NUMBER_WORDS = {"iki", "üç", "dört", "beş", "yedi", "sekiz", "dokuz", "yirmi", "otuz", "kırk", "elli", "altmış",
                "yetmiş", "seksen", "doksan", "yüz", "bin"}
LAW_NUMBER = "6698"
UNITS = r"(?:iş\s+gün|gün|hafta|ay|yıl|saat|dakika)"
WORD_RE = re.compile(r"[a-zçğıöşüâîû0-9]+")
DIGITS_RE = re.compile(r"\d+")
DURATION_RE = re.compile(r"\b(\d+|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\s+(" + UNITS + r")")
ARTICLE_RE = re.compile(r"\b(\d+)\s*(?:\.|'?(?:inci|ıncı|uncu|üncü|nci|ncı|ncu|ncü))?\s*(madde|fıkra|bent)"
                        r"|\b(madde|fıkra|bent)(?:si|sinin|sinde|sine)?\s*(\d+)")
INTERROGATIVE = re.compile(r"\b(mı|mi|mu|mü|mıdır|midir|mudur|müdür|mısın|misin|ne|neler|nedir|nelerdir|nasıl|"
                           r"hangi|hangileri|hangisi|kim|kime|kimin|kimler|nerede|nereye|neden|niçin|niye|kaç|ne zaman|"
                           r"mıyım|miyim|mıyız|miyiz|mısınız|misiniz|mıdır|ister mi)\b")
PREDICATE_END = re.compile(r"(dır|dir|dur|dür|tır|tir|tur|tür|ır|ir|ur|ür|ar|er|maz|mez|lıdır|lidir|"
                           r"gerekir|gerekmektedir|zorundadır|yeterlidir|mümkündür|yoktur|vardır)$")


def words(text: str) -> list[str]:
    return WORD_RE.findall(tr_lower(text))


# "1. Kişisel ..." / "2) ..." at the start of the text or after a space: a list marker, not a number in the content
LIST_MARKER_RE = re.compile(r"(?:^|(?<=\s))\d{1,2}[.)]\s+(?=[A-ZÇĞİÖŞÜ\"'“])")
# sentences of the rewrite prompt itself (data/prompts/teacher_rewrite_system.txt) repeated in the output
PROMPT_ECHO_RE = re.compile(r"soruyu cevaplama|sadece yeniden yaz|soruda olmayan sayı|gündelik ifadeleri|"
                            r"yalnızca yeniden yazılmış sorgu|en fazla iki cümle")


def numbers(text: str) -> set[str]:
    text = LIST_MARKER_RE.sub(" ", text)
    w = words(text)
    return set(DIGITS_RE.findall(text)) | {x for x in w if x in NUMBER_WORDS}


def echoes_prompt(rewrite: str) -> bool:
    return bool(PROMPT_ECHO_RE.search(tr_lower(rewrite)))


def numbers_added(question: str, rewrite: str) -> set[str]:
    return numbers(rewrite) - numbers(question) - {LAW_NUMBER}


def law_number_added(question: str, rewrite: str) -> bool:
    return LAW_NUMBER in numbers(rewrite) and LAW_NUMBER not in numbers(question)


def durations(text: str) -> set[str]:
    return {f"{n} {re.sub(r'\s+', ' ', u)}" for n, u in DURATION_RE.findall(tr_lower(text))}


def duration_added(question: str, rewrite: str) -> set[str]:
    return durations(rewrite) - durations(question)


def articles(text: str) -> set[str]:
    out = set()
    for a, b, c, d in ARTICLE_RE.findall(tr_lower(text)):
        out.add(f"{b or c} {a or d}")
    return out


def article_added(question: str, rewrite: str) -> set[str]:
    return articles(rewrite) - articles(question)


def is_question_like(text: str) -> bool:
    return "?" in text or bool(INTERROGATIVE.search(tr_lower(text)))


ANNOUNCES_ANSWER = re.compile(r"\b(?:soru|sorusu|sorunun|sorusunun|sorunuzun)\s+(?:cevabı|yanıtı)\b|"
                              r"\b(?:cevabı|yanıtı)\s+(?:şöyledir|şu şekildedir)|\b(?:cevabı|yanıtı)\s*:")


def answer_like(rewrite: str) -> bool:
    if ANNOUNCES_ANSWER.search(tr_lower(rewrite)):
        return True
    if is_question_like(rewrite):
        return False
    w = words(rewrite)
    if not w:
        return False
    last = w[-1]
    if last.endswith(("lar", "ler")) and not last.endswith(("lardır", "lerdir")):
        return False
    return bool(PREDICATE_END.search(last))


def analyse(question: str, rewrite: str) -> dict:
    return {"chars": len(rewrite), "words": len(rewrite.split()),
            "numbers_added": sorted(numbers_added(question, rewrite)),
            "law_number_added": law_number_added(question, rewrite),
            "duration_added": sorted(duration_added(question, rewrite)),
            "article_added": sorted(article_added(question, rewrite)),
            "answer_like": answer_like(rewrite), "echoes_prompt": echoes_prompt(rewrite)}
