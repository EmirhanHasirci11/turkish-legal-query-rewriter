# Error analysis (m2_v1)

Recall@5 on the 50-question development set. One question is 0.02 overall; the direct (n=4) and multi-fact (n=3) types are too small for conclusions.

## Questions E-04 misses at Recall@5

E-04 (BM25 Snowball + e5, RRF) has Recall@5 < 1 on 18 of 50 questions (17 with no evidence in the top 5, 1 multi-fact with part of it). 6 have no evidence in the E-04 top 30. E-05 (with the rewrite) retrieves 5 of them in its top 5. Not in the top 30 of any experiment: q026.

First / all evidence rank: where in the E-04 top 30 the first / every evidence fact appears (- = not in top 30). Top 5 in: other experiments with Recall@5 = 1 on the question.

| id | type | source | E-04 R@5 | E-04 R@10 | E-04 R@30 | first_evidence_rank | all_evidence_rank | top5_in |
|---|---|---|---|---|---|---|---|---|
| q001 | paraphrase | kvkk_kanun_6698, Madde 7 | 0.00 | 0.00 | 0.00 | - | - | none |
| q002 | direct | kvkk_kanun_6698, Madde 3 | 0.00 | 0.00 | 1.00 | 11 | 11 | none |
| q006 | paraphrase | teblig_aydinlatma, Madde 5 | 0.00 | 0.00 | 1.00 | 21 | 21 | E-03, E-05 |
| q007 | scenario | teblig_aydinlatma, Madde 5 | 0.00 | 0.00 | 0.00 | - | - | none |
| q013 | scenario | kvkk_kanun_6698, Madde 16 | 0.00 | 0.00 | 1.00 | 19 | 19 | none |
| q014 | scenario | kvkk_kanun_6698, Madde 28 | 0.00 | 0.00 | 0.00 | - | - | none |
| q017 | paraphrase | teblig_aydinlatma, Madde 5 | 0.00 | 0.00 | 1.00 | 18 | 18 | none |
| q019 | scenario | rehber_veri_guvenligi, 3.2 | 0.00 | 0.00 | 0.00 | - | - | none |
| q024 | scenario | kvkk_kanun_6698, Madde 12 | 0.00 | 1.00 | 1.00 | 9 | 9 | E-02, E-05 |
| q025 | direct | yonetmelik_silme_yok_etme_anonim, Madde 10 | 0.00 | 0.00 | 1.00 | 28 | 28 | E-03, E-05 |
| q026 | scenario | rehber_veri_guvenligi, 3.1 | 0.00 | 0.00 | 0.00 | - | - | none |
| q029 | scenario | teblig_aydinlatma, Madde 5 | 0.00 | 0.00 | 1.00 | 29 | 29 | none |
| q030 | multi-fact | kvkk_kanun_6698, Madde 12 | 0.50 | 0.50 | 0.50 | 4 | - | none |
| q031 | scenario | kvkk_kanun_6698, Madde 4 | 0.00 | 0.00 | 1.00 | 15 | 15 | E-03 |
| q033 | direct | kvkk_kanun_6698, Madde 6 | 0.00 | 0.00 | 0.00 | - | - | none |
| q035 | paraphrase | kvkk_kanun_6698, Madde 10 | 0.00 | 0.00 | 1.00 | 11 | 11 | E-03, E-05 |
| q037 | scenario | kvkk_kanun_6698, Madde 11 | 0.00 | 1.00 | 1.00 | 8 | 8 | E-02, E-05 |
| q044 | scenario | rehber_veri_guvenligi, 3.1 | 0.00 | 1.00 | 1.00 | 9 | 9 | none |

Missed by E-04 per type: paraphrase 4/21, scenario 10/22, direct 3/4, multi-fact 1/3.

### Question text (Turkish, from the data) and the cached Gemini rewrite

- **q001** (paraphrase): Kişilerin verileri hangi durumlarda temizlenmeli?  
  rewrite: Kişisel verilerin silinmesi, yok edilmesi veya anonim hale getirilmesini gerektiren haller nelerdir?
- **q002** (direct): Açık rıza nedir?  
  rewrite: Kişisel verilerin korunması mevzuatı kapsamında açık rıza kavramının tanımı nedir?
- **q006** (paraphrase): Kullanıcı sormasa da verileri ne için topladığımızı söylemek zorunda mıyız?  
  rewrite: Veri sorumlusunun, ilgili kişinin talebi olmaksızın kişisel verilerin hangi amaçla işleneceğine yönelik aydınlatma yükümlülüğünü yerine getirme zorunluluğu var mıdır?
- **q007** (scenario): KVKK onayıyla 'metni okudum' kutusunu tek checkbox yapabilir miyim?  
  rewrite: Aydınlatma yükümlülüğünün yerine getirilmesi ile ilgili kişinin açık rızasının alınması işleminin tek bir onay kutusunda birleştirilmesi hukuka uygun mudur?
- **q013** (scenario): yeni şirket veri toplamak için nereye başvurulur  
  rewrite: Kişisel veri işleme faaliyetine başlayacak yeni bir veri sorumlusunun başvurması gereken yetkili merci ve Veri Sorumluları Siciline kayıt yükümlülüğü nedir?
- **q014** (scenario): yakın çevrenin bilgilerinin telefonda barındırılması  
  rewrite: Gerçek kişiler tarafından yakın çevreye ait kişisel verilerin mobil cihazlarda işlenmesi ve saklanması.
- **q017** (paraphrase): Kullanıcıları bilgilendirdiğimizi kim kanıtlamalı  
  rewrite: Aydınlatma yükümlülüğünün ilgili kişiye karşı yerine getirildiğinin ispat yükü kime aittir?
- **q019** (scenario): Çalışanların yaptığı işlemleri belli bir yerde depolamalı mıyım?  
  rewrite: Veri sorumlusunun çalışanların kullanıcı işlem kayıtlarını saklama ve muhafaza etme yükümlülüğü bulunmakta mıdır?
- **q024** (scenario): İş yerinden ayrıldıktan sonra şirketteki verileri kendim paylaşabilir miyim?  
  rewrite: İş akdi sona eren çalışanın, veri sorumlusu bünyesinde yer alan kişisel verileri üçüncü kişilere aktarması kişisel verilerin korunması mevzuatı kapsamında hukuka uygun mudur?
- **q025** (direct): Verileri anonimleştirme, gizleme ne demek?  
  rewrite: Kişisel verilerin anonim hale getirilmesi ve maskelenmesi kavramlarının hukuki tanımı nedir?
- **q026** (scenario): Biri şirketten ayrılırsa bilgileri ile ne yapılmalı?  
  rewrite: İş akdi sona eren ilgili kişinin kişisel verileri hakkında veri sorumlusunun saklama, silme, yok etme veya anonim hale getirme yükümlülükleri nelerdir?
- **q029** (scenario): Veriyi kullanıcıya onaylattığımdan farklı bir şekilde kullanırsam yeniden izin almalı mıyım?  
  rewrite: Kişisel verilerin, ilgili kişiden açık rıza alınan amaçtan farklı bir amaçla işlenmesi durumunda veri sorumlusu tarafından yeniden açık rıza alınması gerekir mi?
- **q030** (multi-fact): Verileri farklı firmaya devrettiğimde bütün güvenlik onlara ait değil mi?  
  rewrite: Kişisel verilerin üçüncü bir kişiye aktarılması halinde veri güvenliğini sağlama yükümlülüğü münhasıran devralan tarafa mı aittir? Kişisel veri aktarımında aktaran veri sorumlusunun veri güvenliğine ilişkin sorumluluğunun kapsamı nedir?
- **q031** (scenario): İleride lazım olur diye ihtiyacımızdan fazla veri toplayabilir miyiz?  
  rewrite: İleride gerçekleşmesi muhtemel amaçlar doğrultusunda, işlendikleri amaçla bağlantılı, sınırlı ve ölçülü olma ilkesine aykırı şekilde kişisel veri toplanması ve işlenmesi hukuka uygun mudur?
- **q033** (direct): Özel verilere hangi örnekler verilebilir?  
  rewrite: Özel nitelikli kişisel veri sayılan veri türleri ve örnekleri nelerdir?
- **q035** (paraphrase): Verinin neden toplandığını belirtmeli miyim?  
  rewrite: Veri sorumlusunun aydınlatma yükümlülüğü kapsamında, kişisel verilerin hangi amaçla işleneceğini ilgili kişiye bildirmesi zorunlu mudur?
- **q037** (scenario): Bir bilgimi yanlış kaydetmişler, ne yapabilirim?  
  rewrite: Kişisel verilerin eksik veya yanlış işlenmiş olması halinde ilgili kişinin düzeltilmesini talep etme hakkı ve veri sorumlusuna başvuru usulü.
- **q044** (scenario): Verileri yöneten kişiye tüm yetkileri versem olur mu?  
  rewrite: Veri sorumlusunun kişisel verilerin işlenmesi ve yönetilmesine dair tüm yetkilerini veri işleyene devretmesi mevzuata uygun mudur? Kişisel verilere erişim ve veri işleme süreçlerinde sınırsız yetkilendirme yapılması mümkün müdür?

## Recall@5 by question type

| type | n | E-01 | E-02 | E-03 | E-04 | E-05 | best |
|---|---|---|---|---|---|---|---|
| paraphrase | 21 | 0.48 | 0.57 | 0.81 | 0.81 | 0.90 | E-05 |
| scenario | 22 | 0.18 | 0.55 | 0.41 | 0.55 | 0.59 | E-05 |
| direct | 4 | 0.00 | 0.25 | 0.50 | 0.25 | 0.50 | E-03, E-05 |
| multi-fact | 3 | 0.33 | 0.33 | 0.50 | 0.83 | 0.83 | E-04, E-05 |
| all | 50 | 0.30 | 0.52 | 0.59 | 0.65 | 0.73 | E-05 |

Figure: `figures/m2_v1/recall5_by_type.png`.

## Wins and losses against E-04 at Recall@5

Gained: questions where the experiment's Recall@5 is higher than E-04's; lost: lower.

| exp | type | n | gained | lost | net | gained_ids | lost_ids |
|---|---|---|---|---|---|---|---|
| E-01 | paraphrase | 21 | 0 | 7 | -7 | - | q005 q009 q011 q012 q022 q023 q027 |
| E-01 | scenario | 22 | 0 | 8 | -8 | - | q004 q018 q020 q036 q039 q041 q048 q050 |
| E-01 | direct | 4 | 0 | 1 | -1 | - | q003 |
| E-01 | multi-fact | 3 | 0 | 2 | -2 | - | q010 q030 |
| E-01 | all | 50 | 0 | 18 | -18 | - | q003 q004 q005 q009 q010 q011 q012 q018 q020 q022 q023 q027 q030 q036 q039 q041 q048 q050 |
| E-02 | paraphrase | 21 | 0 | 5 | -5 | - | q005 q015 q022 q023 q042 |
| E-02 | scenario | 22 | 2 | 2 | 0 | q024 q037 | q004 q048 |
| E-02 | direct | 4 | 0 | 0 | 0 | - | - |
| E-02 | multi-fact | 3 | 0 | 2 | -2 | - | q010 q030 |
| E-02 | all | 50 | 2 | 9 | -7 | q024 q037 | q004 q005 q010 q015 q022 q023 q030 q042 q048 |
| E-03 | paraphrase | 21 | 2 | 2 | 0 | q006 q035 | q009 q012 |
| E-03 | scenario | 22 | 1 | 4 | -3 | q031 | q004 q020 q036 q040 |
| E-03 | direct | 4 | 1 | 0 | 1 | q025 | - |
| E-03 | multi-fact | 3 | 0 | 1 | -1 | - | q049 |
| E-03 | all | 50 | 4 | 7 | -3 | q006 q025 q031 q035 | q004 q009 q012 q020 q036 q040 q049 |
| E-05 | paraphrase | 21 | 2 | 0 | 2 | q006 q035 | - |
| E-05 | scenario | 22 | 2 | 1 | 1 | q024 q037 | q050 |
| E-05 | direct | 4 | 1 | 0 | 1 | q025 | - |
| E-05 | multi-fact | 3 | 0 | 0 | 0 | - | - |
| E-05 | all | 50 | 5 | 1 | 4 | q006 q024 q025 q035 q037 | q050 |
