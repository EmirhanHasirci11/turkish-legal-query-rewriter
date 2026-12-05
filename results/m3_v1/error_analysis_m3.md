# M3 error and bias analysis (run m3_v1)

Development set, 50 questions; one question is 0.02 of a mean. Types: paraphrase 21, scenario 22, direct 4, multi-fact 3 (direct and multi-fact are too small to read alone).

## Students against the teacher, per question type

A question is gained (lost) when the student's Recall@k is higher (lower) than the teacher's at the same stage. net = sum of the per-question differences (multi-fact questions count fractions).

**E-08 vs E-05 (fuse, student v1), R@5**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 1 | -1.00 |  | q006 |
| scenario | 22 | 1 | 1 | 0.00 | q050 | q048 |
| direct | 4 | 0 | 1 | -1.00 |  | q025 |
| multi-fact | 3 | 0 | 0 | 0.00 |  |  |
| all | 50 | 1 | 3 | -2.00 | q050 | q006 q025 q048 |

**E-08 vs E-05 (fuse, student v1), R@10**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 0 | 0.00 |  |  |
| scenario | 22 | 0 | 2 | -2.00 |  | q013 q048 |
| direct | 4 | 0 | 0 | 0.00 |  |  |
| multi-fact | 3 | 0 | 1 | -0.50 |  | q030 |
| all | 50 | 0 | 3 | -2.50 |  | q013 q030 q048 |

**E-09 vs E-05 (fuse, student v2), R@5**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 0 | 0.00 |  |  |
| scenario | 22 | 2 | 0 | 2.00 | q031 q050 |  |
| direct | 4 | 1 | 1 | 0.00 | q002 | q025 |
| multi-fact | 3 | 0 | 0 | 0.00 |  |  |
| all | 50 | 3 | 1 | 2.00 | q002 q031 q050 | q025 |

**E-09 vs E-05 (fuse, student v2), R@10**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 0 | 0.00 |  |  |
| scenario | 22 | 0 | 1 | -1.00 |  | q013 |
| direct | 4 | 0 | 0 | 0.00 |  |  |
| multi-fact | 3 | 0 | 1 | -0.50 |  | q030 |
| all | 50 | 0 | 2 | -1.50 |  | q013 q030 |

**E-10 vs E-06 (full pipeline, student v2), R@5**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 0 | 0.00 |  |  |
| scenario | 22 | 0 | 1 | -1.00 |  | q014 |
| direct | 4 | 0 | 0 | 0.00 |  |  |
| multi-fact | 3 | 0 | 0 | 0.00 |  |  |
| all | 50 | 0 | 1 | -1.00 |  | q014 |

**E-10 vs E-06 (full pipeline, student v2), R@10**

| type | n | gained | lost | net_recall | gained_ids | lost_ids |
|---|---|---|---|---|---|---|
| paraphrase | 21 | 0 | 0 | 0.00 |  |  |
| scenario | 22 | 0 | 2 | -2.00 |  | q014 q020 |
| direct | 4 | 0 | 0 | 0.00 |  |  |
| multi-fact | 3 | 0 | 0 | 0.00 |  |  |
| all | 50 | 0 | 2 | -2.00 |  | q014 q020 |

## Recall@5 per evidence document

Questions grouped by the document their evidence is in.

| document | n | E-04 | E-05 | E-06 | E-09 | E-10 | E-11-T | E-11-S |
|---|---|---|---|---|---|---|---|---|
| Law 6698 | 22 | 0.57 | 0.70 | 0.91 | 0.80 | 0.86 | 0.86 | 0.77 |
| Data security guide | 11 | 0.73 | 0.73 | 0.82 | 0.73 | 0.82 | 0.55 | 0.55 |
| Notice communiqué | 6 | 0.33 | 0.50 | 0.67 | 0.50 | 0.67 | 1.00 | 1.00 |
| Erasure regulation | 6 | 0.83 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 1.00 |
| Special categories guide | 5 | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | 0.80 |

## Rewrite quality

Rule-based flags (`tlqr/rewrite_analysis.py`), counts out of 50 rewrites. *answer-like*: a statement instead of a question or search phrase (no question mark or interrogative, ends in a finite predicate); *echoes the prompt*: repeats a sentence of the rewrite prompt; *adds a number / duration / article no.*: not in the question (list markers such as '1.' are not numbers; '6698', the Law's number, counted separately). Every flagged rewrite is in `rewrite_flags.csv` and listed below for checking by hand.

| label | n | median chars | median words | max chars | answer-like | echoes the prompt | adds a number | adds a duration | adds an article no. | adds '6698' |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemini teacher | 50 | 143 | 17 | 239 | 0 | 0 | 0 | 0 | 0 | 0 |
| Llama-3.1-8B zero-shot | 50 | 214 | 23 | 1016 | 28 | 0 | 3 | 0 | 3 | 8 |
| Llama-3.1-8B QLoRA v1 | 50 | 145 | 17 | 234 | 1 | 0 | 0 | 0 | 0 | 2 |
| Llama-3.1-8B QLoRA v2 | 50 | 138 | 17 | 244 | 1 | 0 | 0 | 0 | 0 | 0 |
| Qwen3-4B zero-shot | 50 | 249 | 30 | 757 | 41 | 0 | 6 | 5 | 1 | 41 |
| Qwen3-4B QLoRA v1 | 50 | 142 | 17 | 356 | 0 | 0 | 0 | 0 | 0 | 0 |
| Kumru-2B zero-shot | 50 | 147 | 19 | 575 | 19 | 9 | 6 | 2 | 0 | 3 |
| Kumru-2B QLoRA v1 | 50 | 142 | 16 | 332 | 0 | 0 | 0 | 0 | 0 | 2 |

### Flagged: Gemini teacher (0)

None.

### Flagged: Llama-3.1-8B zero-shot (30)

| id | flags | rewrite |
|---|---|---|
| q001 | answer-like | Kişisel verilerin silinmesi, kişisel verilerin hukuka aykırı olarak işlenmesi riskini ortadan kaldırmak veya kişisel verilerin hukuka uygun olarak işlenmesi için gerekli olan amacın ortadan kalkması durumunda gerçekleştirilir. |
| q002 | answer-like | Kişisel verilerin işlenmesine ilişkin ilgili kişinin, veri işleme faaliyetinin amacını ve kapsamı hakkında bilgilendirilmesinden sonra, veri işleme faaliyetine ilişkin onayını açıkça ve özgürce verdiği durum, açık rıza olarak tanımlanır. |
| q004 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Veri sorumlusunun, veri sorumlusunun yetkilendirilmiş temsilcisine, veri sorumlusunun yetkilendirilmiş temsilcisine, Kişisel Verileri Koruma Kurulu'na ve veri sorumlusunun aydınlatma yükümlülüğü kapsamında aydınlatılmış olan ilgili kişilere, kişisel verilerin sızdırılması halinde, kişisel verilerin sızdırılması ve sızdırılan kişisel verilerin niteliği ile sızdırılan kişisel verilerin sızdırılmasının nedenleri ve sonuçları hakkında bilgi verilmesi gerekmektedir. |
| q007 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunun cevabı: "KVKK onayıyla metni okudum" kutusunu tek checkbox olarak sunabilir miyim? |
| q009 | answer-like | Kişisel verilerin korunması kapsamında, veri sorumlusu tarafından kişisel verilerin işlenmesi sırasında, hassas veri olarak kabul edilen kişisel verilerin işlenmesi ve korunması hususunda 6698 sayılı Kişisel Verilerin Korunması Kanunu, ilgili yönetmelik, tebliğ ve Kurum rehberlerinde herhangi bir düzenleme bulunmamaktadır. |
| q015 | answer-like | Kişisel verilerin silinmesi, kişisel verilerin veri sorumlusu tarafından kişisel verilerin silinmesi, yok edilmesi veya anonim hale getirilmesi işlemlerini ifade eder. |
| q016 | answer-like | Kişisel verilerin silinmesi durumunda, silme işleminin kaydı tutulmalıdır. |
| q020 | answer-like | Kişisel verilerin korunması kapsamında, kişisel verilerin sınıflandırılmasında hassas veri olarak kabul edilenler arasında, ilgili kişinin fizyonomik özelliklerini içeren kişisel verileri sayılır. Bu kapsamda, kişisel verilerin korunması kanunu kapsamında, kişisel verilerin sınıflandırılmasında hassas veri olarak kabul edilenler arasında, ilgili kişinin fotoğrafı da yer alır. |
| q021 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunun cevabı: 6698 sayılı Kişisel Verilerin Korunması Kanunu kapsamında veri sorumlusuna başvuruda bulunulduğunda, başvurunun cevap verilmediği veya başvuruya yeterli cevap verilmediği hallerde, veri sahibi ilgili kişi, Kişisel Veri Sorumluları Sicili'nde (KVKKS) kaydı bulunan Kişisel Veri Sorumluları Hakem Heyetine başvurabilir. |
| q022 | answer-like | Kişisel verilerin korunmasıyla ilgili kişi, veri sorumlusunun kişisel verilerin hukuka uygun olarak işlenmesini ve korunmasını sağlamasını talep edebilir. |
| q023 | answer-like | Kişisel verilerin işlenmesine ilişkin olarak, ilgili kişinin açık rızası alınmalıdır. |
| q024 | answer-like | Kişisel verilerin korunmasıyla ilgili sorum, veri sorumlusunun kişisel verilerin işlenmesinden sonra, kişisel verilerin işlenmesinin durdurulmasına ve kişisel verilerin silinmesine ilişkin yükümlülüğü olup, bu yükümlülükten işten ayrılan ilgili kişi sorumludur. |
| q025 | answer-like | Kişisel verilerin anonimleştirilmesi, kişisel verilerin bir kişiyle ilişkilendirilemeyecek hale getirilmesini; kişisel verilerin gizlenmesi, kişisel verilerin ancak yetkili kişiler tarafından erişilebilmesini ifade eder. |
| q026 | answer-like | Kişisel verilerin silinmesi, yok edilmesi veya anonim hale getirilmesi ile ilgili işlemler, veri sorumlusunun veri işleme faaliyetinin sona ermesi durumunda, kişisel verilerin silinmesi, yok edilmesi veya anonim hale getirilmesine ilişkin yükümlülüğü yerine getirmesi gerekmektedir. |
| q027 | answer-like, number 16, article madde 16 | Kişisel verilerin yedeklerine kimler ulaşabilir sorusunun cevabı, 6698 sayılı Kişisel Verilerin Korunması Kanunu'nun 16. maddesinde yer alan "Veri Yedeklerinin Ulaşılabilirliği" başlıklı bölümde düzenlenmiştir. Buna göre, ilgili kişi, veri sorumlusu ve veri işleyen, kişisel verilerin yedeklerinin ulaşılabilirliğini sağlamakla yükümlüdür. |
| q028 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: "Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı şöyledir: |
| q030 | answer-like | Kişisel verilerin korunması kapsamında, veri sorumlusu olarak kişisel verileri devir edildiğinde, devralan veri sorumlusu da kişisel verilerin korunmasıyla ilgili yükümlülükleri yerine getirmek zorundadır. |
| q031 | number 5, article madde 5 | 6698 sayılı Kişisel Verilerin Korunması Kanunu'nun 5. maddesinde yer alan "Veri işleme amacının mücbir sebep olmaması" hali ile "Veri işleme amacının değişmesi" hali, veri sorumlusunun veri işleme amacının dışında kişisel verileri işleyip işlemediğini belirlemek için hangi kişisel verilerin işlendiğini ve hangi amaçlarla işlendiğini açıkça ortaya koyması gerektiği hususunda düzenlemeler içermektedir. |
| q033 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunun cevabı: Kişisel verilerin korunmasıyla ilgili sorunun cevabı: "Kişisel verilerin korunmasıyla ilgili sorularım var. Hangi örnekler özel verilere örnek olarak verilebilir?" |
| q034 | number 5, article madde 5 | Kişisel verilerin, sağlık hizmetleri ile ilgili faaliyetlerde teşhis, tedavi ve bakım hizmetlerinin yürütülmesi amacıyla işlenmesinin, 6698 sayılı Kanun'un 5. maddesinde düzenlenen "İlgili kişinin temel hak ve özgürlüklerine zarar vermemek kaydıyla, veri sorumlusunun meşru menfaatleri için veri işlenmesinin zorunlu olması" hukuki sebebine dayalı olarak gerçekleştirilebileceği hususunda görüşümüzü bildirmek istiyoruz. |
| q035 | answer-like | Kişisel verilerin toplandığı amaçlar ile ilgili kişiye bilgi verilmesi zorunludur. |
| q036 | answer-like | Kişisel verilerin korunmasıyla ilgili kararların iptalini talep etmek için veri sorumlusuna başvurmak gerekir. |
| q037 | answer-like | Kişisel verilerin hatalı kaydedilmesi durumunda, veri sorumlusu tarafından kişisel verilerin hatalı kaydedilmesi nedeniyle oluşabilecek zararlardan veri sorumlusu sorumlu olacaktır. Bu nedenle, kişisel verilerin hatalı kaydedilmesi durumunda veri sorumlusu tarafından kişisel verilerin düzeltilmesi talebi ile başvuruda bulunulması gerekmektedir. |
| q038 | answer-like | Kişisel verilerin korunmasıyla ilgili olarak, veri sorumlusunun başvuru ücreti talep etme hakkı bulunmamaktadır. |
| q039 | answer-like | Kişisel verilerin korunmasıyla ilgili başvuruların, veri sorumlusuna hitaben yazılı olarak veya diğer iletişim araçları ile yapılması gerektiği hususunda 6698 sayılı Kanun ve ilgili yönetmelikte herhangi bir düzenleme bulunmamaktadır. |
| q041 | answer-like | Kişisel verilerin silinmesi ve yok edilmesi ile ilgili olarak, veri sorumlusu tarafından kişisel verilerin silinmesi ve yok edilmesi işlemleri, kişisel verilerin işlenmesini gerektiren amacın ortadan kalkması halinde, kişisel verilerin silinmesi ve yok edilmesi yükümlülüğü doğar. |
| q043 | answer-like | Kişisel verilerin korunmasıyla ilgili sorunuzun cevabı, 6698 sayılı Kişisel Verilerin Korunması Kanunu, ilgili yönetmelik, tebliğ ve Kurum rehberlerinde kullanılan hukuki terimlerle yeniden yazılır: "Kişisel verilerin korunmasıyla ilgili aydınlatma metninin içeriği ne şekilde olmalıdır?" |
| q044 | answer-like | Kişisel verilerin korunmasıyla ilgili olarak, veri sorumlusuna tüm yetkiler verilmesinin hukuken geçerli olmayacağı sorusudur. |
| q047 | answer-like | Kişisel verilerin korunmasıyla ilgili olarak, veri sorumluları çalışanlarına, kişisel verilerin işlenmesi, saklanması, paylaşılması, silinmesi ve yok edilmesi ile ilgili yükümlülüklerini, kişisel verilerin korunmasıyla ilgili hukuki düzenlemeleri ve veri güvenliğine ilişkin kuralları, veri sorumlusu olarak görevlerini ve kişisel verilerin korunmasıyla ilgili yükümlülüklerini bilme ve uygulama becerisi kazandırma eğitimleri verilmelidir. |
| q049 | answer-like | Kişisel verilerin korunmasıyla ilgili olarak hassas verilerin işlenmesi ve korunmasıyla ilgili olarak veri sorumluları, kişisel verilerin hukuka uygun olarak işlenmesini ve korunmasını sağlamakla yükümlüdür. |

### Flagged: Llama-3.1-8B QLoRA v1 (1)

| id | flags | rewrite |
|---|---|---|
| q002 | answer-like | Açık rıza, veri sorumlusunun meşru menfaati kapsamında ilgili kişinin kişisel verilerinin işlenmesine yönelik açık ve özgür iradesi ifade eder. |

### Flagged: Llama-3.1-8B QLoRA v2 (1)

| id | flags | rewrite |
|---|---|---|
| q002 | answer-like | İlgili kişinin açık rızası, veri sorumlusuna kişisel verilerinin işlenmesine yönelik özgür iradesini ve açıkça beyanını ifade eder. |

## Questions the student loses: evidence terms the teacher's rewrite names and the student's does not

Questions the student loses at R@5 or R@10. Content words (5+ letters, matched by their first five letters; the domain's most general words such as kişisel / veri / ilgili left out) that are in the evidence sentence and in the teacher's rewrite but in neither the student's rewrite nor the question, and the other way round. A heuristic: a missing word is not always the reason for the loss.

**E-08 vs E-05 (fuse, student v1)** (5 questions lost at R@5 or R@10)

| id | lost at | type | question | teacher rewrite | student rewrite | only in teacher's rewrite | only in student's |
|---|---|---|---|---|---|---|---|
| q006 | R@5 | paraphrase | Kullanıcı sormasa da verileri ne için topladığımızı söylemek zorunda mıyız? | Veri sorumlusunun, ilgili kişinin talebi olmaksızın kişisel verilerin hangi amaçla işleneceğine yönelik aydınlatma yükümlülüğünü yerine getirme zorunluluğu var mıdır? | Veri sorumlusunun, ilgili kişiden kişisel veri elde etmesi sırasında veri işleme amacını ilgili kişiye bildirme yükümlülüğü bulunmakta mıdır? | kişinin, talebi, aydınlatma, getirme | - |
| q013 | R@10 | scenario | yeni şirket veri toplamak için nereye başvurulur | Kişisel veri işleme faaliyetine başlayacak yeni bir veri sorumlusunun başvurması gereken yetkili merci ve Veri Sorumluları Siciline kayıt yükümlülüğü nedir? | Veri sorumlusu sıfatını haiz yeni kurulan şirketlerin kişisel veri işleme faaliyetlerinde veri işleme envanteri ve aydınlatma metni hazırlama usul ve esasları nelerdir? | başlayacak, siciline | - |
| q025 | R@5 | direct | Verileri anonimleştirme, gizleme ne demek? | Kişisel verilerin anonim hale getirilmesi ve maskelenmesi kavramlarının hukuki tanımı nedir? | Kişisel verilerin anonim hale getirilmesi ve gizlenmesi kavramlarının tanımı nedir? | - | - |
| q030 | R@10 | multi-fact | Verileri farklı firmaya devrettiğimde bütün güvenlik onlara ait değil mi? | Kişisel verilerin üçüncü bir kişiye aktarılması halinde veri güvenliğini sağlama yükümlülüğü münhasıran devralan tarafa mı aittir? Kişisel veri aktarımında aktaran veri sorumlusunun veri güvenliğine ilişkin sorumluluğunun kapsamı nedir? | Kişisel verilerin aktarım yoluyla devri halinde, alıcı tarafın veri güvenliğine ilişkin yükümlülükleri ve sorumluluğu devralınır mı? | - | - |
| q048 | R@5 | scenario | Basılı belgeleri ve harici diskleri nasıl saklamalıyım? | Fiziksel ortamda basılı olarak ve taşınabilir veri depolama ortamlarında tutulan kişisel verilerin muhafazası ile veri güvenliğinin teminine yönelik veri sorumlusunca alınması gereken teknik ve idari tedbirler nelerdir? | Veri sorumlusunun fiziki ortamda muhafaza ettiği kişisel verilerin saklanması ve imha usul ve esasları nelerdir? | tutulan, güvenliğinin, alınması | - |

**E-09 vs E-05 (fuse, student v2)** (3 questions lost at R@5 or R@10)

| id | lost at | type | question | teacher rewrite | student rewrite | only in teacher's rewrite | only in student's |
|---|---|---|---|---|---|---|---|
| q013 | R@10 | scenario | yeni şirket veri toplamak için nereye başvurulur | Kişisel veri işleme faaliyetine başlayacak yeni bir veri sorumlusunun başvurması gereken yetkili merci ve Veri Sorumluları Siciline kayıt yükümlülüğü nedir? | Veri sorumlusu sıfatını haiz olan yeni kurulan şirketin kişisel veri işleme faaliyeti kapsamında veri işleme şartları ve hukuki yükümlülükleri kapsamında Kişisel Verileri Koruma Kurumu nezdinde başvuruda bulunulması gereken merci ve usul nedir? | başlayacak, siciline | - |
| q025 | R@5 | direct | Verileri anonimleştirme, gizleme ne demek? | Kişisel verilerin anonim hale getirilmesi ve maskelenmesi kavramlarının hukuki tanımı nedir? | Kişisel verilerin anonim hale getirilmesi ve gizlenmesi kavramlarının tanımı nedir? | - | - |
| q030 | R@10 | multi-fact | Verileri farklı firmaya devrettiğimde bütün güvenlik onlara ait değil mi? | Kişisel verilerin üçüncü bir kişiye aktarılması halinde veri güvenliğini sağlama yükümlülüğü münhasıran devralan tarafa mı aittir? Kişisel veri aktarımında aktaran veri sorumlusunun veri güvenliğine ilişkin sorumluluğunun kapsamı nedir? | Kişisel verilerin aktarılması halinde, aktarım yapılan alıcı veri sorumlusu tarafından kişisel verilerin korunması ve veri güvenliğinin sağlanması yükümlülükleri kime aittir? | - | - |

**E-10 vs E-06 (full pipeline, student v2)** (2 questions lost at R@5 or R@10)

| id | lost at | type | question | teacher rewrite | student rewrite | only in teacher's rewrite | only in student's |
|---|---|---|---|---|---|---|---|
| q014 | R@5 | scenario | yakın çevrenin bilgilerinin telefonda barındırılması | Gerçek kişiler tarafından yakın çevreye ait kişisel verilerin mobil cihazlarda işlenmesi ve saklanması. | İlgili kişilerin yakınlarının kişisel verilerinin mobil cihazlarda muhafaza edilmesi ve işlenmesi. | gerçek | - |
| q020 | R@10 | scenario | Personel kartlarına fotoğraf eklemek hassas veri midir? | Çalışan kimlik kartlarında fotoğraf yer alması veya işlenmesi özel nitelikli kişisel veri niteliğinde midir? | İlgili kişilere ait çalışan kartlarına eklenen görsel veri niteliğindeki fotoğraf kişisel verilerin özel nitelikli kişisel veri niteliği taşıyıp taşımadığı. | işlenmesi | - |

**student v1 full pipeline vs E-06** (4 questions lost at R@5 or R@10)

| id | lost at | type | question | teacher rewrite | student rewrite | only in teacher's rewrite | only in student's |
|---|---|---|---|---|---|---|---|
| q001 | R@10 | paraphrase | Kişilerin verileri hangi durumlarda temizlenmeli? | Kişisel verilerin silinmesi, yok edilmesi veya anonim hale getirilmesini gerektiren haller nelerdir? | Kişisel verilerin saklama ve imha edilme usul ve esasları kapsamında veri sorumlusunun işleme amacının ortadan kalkması halinde kişisel verilerin silinmesi veya yok edilmesi zorunlu mudur? | anonim, getirilmesini, gerektiren | sorumlusunun, ortadan, kalkması |
| q013 | R@5 | scenario | yeni şirket veri toplamak için nereye başvurulur | Kişisel veri işleme faaliyetine başlayacak yeni bir veri sorumlusunun başvurması gereken yetkili merci ve Veri Sorumluları Siciline kayıt yükümlülüğü nedir? | Veri sorumlusu sıfatını haiz yeni kurulan şirketlerin kişisel veri işleme faaliyetlerinde veri işleme envanteri ve aydınlatma metni hazırlama usul ve esasları nelerdir? | başlayacak, siciline | - |
| q014 | R@5 | scenario | yakın çevrenin bilgilerinin telefonda barındırılması | Gerçek kişiler tarafından yakın çevreye ait kişisel verilerin mobil cihazlarda işlenmesi ve saklanması. | Aile bireylerinin ve yakınların kişisel verilerinin mobil cihazlarda muhafaza edilmesi ve işlenmesi. | gerçek, kişiler | - |
| q017 | R@5 | paraphrase | Kullanıcıları bilgilendirdiğimizi kim kanıtlamalı | Aydınlatma yükümlülüğünün ilgili kişiye karşı yerine getirildiğinin ispat yükü kime aittir? | Veri sorumlusunun ilgili kişilere yönelik aydınlatma yükümlülüğünü yerine getirdiğine dair delil ve kanıtların kim tarafından tutulan kayıtlarda işlenmesi. | ispat, aittir | sorumlusunun |

