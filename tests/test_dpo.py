import sys
from pathlib import Path

import pytest

from tlqr.dpo import answers, make_pairs, neighbours, new_number

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def test_new_number():
    assert new_number("Ne kadar saklanır?", "6698 sayılı Kanun kapsamında saklama süresi nedir?")
    assert new_number("Ne kadar saklanır?", "Veriler otuz gün içinde silinir mi?")
    assert not new_number("30 gün geçti ne yapayım?", "Başvuruya 30 gün içinde cevap verilmemesi halinde ne yapılır?")
    assert not new_number("Biri verimi aldı", "Bir ilgili kişinin verisinin alınması")


def test_answers():
    assert answers("İlgili kişinin açık rızası zorunludur.")
    assert answers("Evet, açık rıza gerekir mi?")
    assert answers("Veri sorumlusu verileri silebilir. Şartları nelerdir?")
    for ok in ("Açık rıza alınması zorunlu mudur?", "Veri işleme şartları nelerdir.", "Açık rızanın geçerlilik şartları",
               "Kişisel verilerin aktarılmasının hukuka uygunluğu.", "Alınması gereken teknik ve idari tedbirler",
               "Verinin silinip silinmeyeceği.", "Saklama süresinin tespiti.", "Açık rıza şartı.",
               "Üyeleri seçmeye yetkili merciler.", "Veri güvenliğine yönelik riskler."):
        assert not answers(ok), ok


def s(k, rank, text=None, found=True):
    return {"k": k, "rank": rank, "found": found, "rewrite": text or f"kişisel verinin durumu {'x' * (k + 1)} nedir?",
            "truncated": False}


def test_strict_pairs():
    out = make_pairs("soru", [s(0, 3), s(1, 1), s(2, 5), s(3, 11), s(4, 40, found=False), s(5, 10), s(6, 90), s(7, 6)])
    assert [(c["k"], r["k"]) for c, r in out] == [(1, 6), (0, 4)]
    assert make_pairs("soru", [s(0, 1), s(1, 10)]) == []


def test_relaxed_pairs_and_filters():
    assert [(c["k"], r["k"]) for c, r in make_pairs("soru", [s(0, 8), s(1, 13), s(2, 9)], True)] == [(0, 1)]
    assert make_pairs("soru", [s(0, 1, "Bu zorunludur."), s(1, 50)]) == []


def test_neighbours():
    pool = [{"chunk_id": "a0", "doc": "a", "n": 0}, {"chunk_id": "a1", "doc": "a", "n": 1},
            {"chunk_id": "a3", "doc": "a", "n": 3}, {"chunk_id": "b2", "doc": "b", "n": 2}]
    n = neighbours(pool)
    assert n["a0"] == {0, 1} and n["a3"] == {2} and n["b2"] == {3}


def test_dpo_loss():
    torch = pytest.importorskip("torch")
    import dpo
    z = torch.zeros(1)
    assert abs(dpo.dpo_loss(z, z, z, z, 0.1).item() - 0.6931) < 1e-3
    assert dpo.dpo_loss(z + 10, z, z, z, 0.1) < dpo.dpo_loss(z, z, z, z, 0.1)


def test_choose_epoch():
    from tlqr.dpo import choose_epoch
    assert choose_epoch({1: 0.5, 2: 0.6, 3: 0.6}) == 2
    assert choose_epoch({1: 0.6, 2: 0.5, 3: 0.6}) == 1
