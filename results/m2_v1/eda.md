# Exploratory analysis (m2_v1)

## Chunks

- 153 chunks of at most 192 words with 48-word overlap, cut per document.
- Length: median 192, min 63, 148 chunks have the full 192 words.
- Length in e5 tokens: median 339, max 412; 0 chunks exceed the 512-token input limit, so the dense model sees every chunk in full.

| Document | Chunks | Words in chunks (with overlap) |
|---|---|---|
| rehber_ozel_nitelikli | 76 | 14463 |
| kvkk_kanun_6698 | 42 | 7943 |
| rehber_veri_guvenligi | 20 | 3716 |
| yonetmelik_silme_yok_etme_anonim | 10 | 1835 |
| teblig_aydinlatma | 5 | 888 |

## Questions

- Development set: 50 questions; question length median 7 words (range 3-16); evidence length median 18 words.
- Abstention set: 10 questions, median length 8 words.

## Question-evidence word overlap (development set)

Share of a question's distinct tokens that occur in its evidence (first alternative of each fact).

| Type | n | Mean overlap, no stemming | Mean overlap, Snowball |
|---|---|---|---|
| paraphrase | 21 | 0.15 | 0.27 |
| scenario | 22 | 0.07 | 0.13 |
| direct | 4 | 0.17 | 0.22 |
| multi-fact | 3 | 0.00 | 0.08 |
| all | 50 | 0.11 | 0.19 |

Questions with no shared token: 27 without stemming, 15 with Snowball.
