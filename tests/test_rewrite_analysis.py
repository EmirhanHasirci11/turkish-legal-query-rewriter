"""Rule-based rewrite checks (tlqr.rewrite_analysis). No model."""
from tlqr.rewrite_analysis import analyse, answer_like, article_added, duration_added, numbers_added


def test_numbers_added_ignores_numbers_in_the_question_and_the_law_number():
    assert numbers_added("Başvuruya kaç günde cevap verilir?", "Başvuru en geç 30 gün içinde sonuçlandırılır.") == {"30"}
    assert numbers_added("30 gün içinde mi?", "30 gün içinde mi sonuçlandırılır?") == set()
    assert numbers_added("Kanun ne diyor?", "6698 sayılı Kanun kapsamında ilgili kişinin hakları nelerdir?") == set()
    assert numbers_added("Ne kadar saklanır?", "Kişisel veriler üç yıl saklanır.") == {"üç"}
    assert numbers_added("Bir şirket ne yapmalı?", "Bir veri sorumlusunun yükümlülükleri nelerdir?") == set()


def test_list_markers_and_prompt_echo_are_not_numbers():
    from tlqr.rewrite_analysis import echoes_prompt
    assert numbers_added("Ne yapılmalı?", "1. Kişisel veriler silinir. 2. İlgili kişiye bildirilir.") == set()
    assert numbers_added("Ne yapılmalı?", "Kanunun 16. maddesi") == {"16"}
    assert echoes_prompt("1. Soruyu cevaplama, sadece yeniden yaz. 2. Soruda olmayan sayı ekleme.")
    assert not echoes_prompt("Veri sorumlusunun yükümlülükleri nelerdir?")


def test_duration_and_article():
    assert duration_added("Ne zaman bildirilmeli?", "İhlal 72 saat içinde Kurula bildirilir.") == {"72 saat"}
    assert duration_added("Ne zaman?", "En geç otuz gün içinde") == {"otuz gün"}
    assert article_added("Ne yapılır?", "Kanunun 11. maddesi kapsamında haklar") == {"madde 11"}
    assert article_added("Ne yapılır?", "madde 7 uyarınca silme") == {"madde 7"}


def test_answer_like():
    assert answer_like("İlgili kişinin açık rızası, kişisel verilerinin işlenmesine yönelik özgür iradesini ifade eder.")
    assert answer_like("Veri sorumlusu başvuruyu en geç otuz gün içinde sonuçlandırmak zorundadır.")
    assert not answer_like("Açık rıza kavramının tanımı nedir?")
    assert not answer_like("Veri sorumlusunun başvuruya cevap verme süresi")
    assert not answer_like("Kişisel verilerin silinmesi gerekir mi")
    assert not answer_like("Veri sorumlusunun yükümlülükleri ve karşılaması gereken masraflar.")
    assert answer_like("Yedeklere kimler ulaşabilir sorusunun cevabı, Kanunun 16. maddesinde düzenlenmiştir.")
    assert answer_like("Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: veriler silinir.")
    assert not answer_like("Veri sorumlusunun başvuruya cevabı verme süresi nedir?")


def test_analyse_fields():
    a = analyse("Soru?", "6698 sayılı Kanun uyarınca 30 gün içinde cevap verilir.")
    assert a["law_number_added"] and a["numbers_added"] == ["30"] and a["duration_added"] == ["30 gün"]
    assert a["answer_like"] and a["words"] == 9
