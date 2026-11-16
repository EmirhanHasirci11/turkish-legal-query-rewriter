"""Word chunking."""
import pytest

from tlqr.chunking import chunk_corpus, chunk_words

TEXT = " ".join(str(i) for i in range(10))


def test_no_overlap():
    assert chunk_words(TEXT, 4) == ["0 1 2 3", "4 5 6 7", "8 9"]


def test_overlap_repeats_words_and_stops_at_the_end():
    assert chunk_words(TEXT, 4, 2) == ["0 1 2 3", "2 3 4 5", "4 5 6 7", "6 7 8 9"]


def test_short_and_empty_text():
    assert chunk_words("a b", 4, 1) == ["a b"]
    assert chunk_words("", 4) == []


def test_bad_arguments():
    with pytest.raises(ValueError):
        chunk_words(TEXT, 0)
    with pytest.raises(ValueError):
        chunk_words(TEXT, 4, 4)


def test_corpus_chunks_never_mix_documents():
    chunks = chunk_corpus({"a": "x " * 5, "b": "y " * 3}, size=4, overlap=1)
    assert [(c["id"], c["doc"]) for c in chunks] == [(0, "a"), (1, "a"), (2, "b")]
    assert all(set(c["text"].split()) == {"x" if c["doc"] == "a" else "y"} for c in chunks)
