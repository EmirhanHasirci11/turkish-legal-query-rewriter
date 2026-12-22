# Answer evaluation rule (written 2026-12-22, before any answer was generated)

**Questions and systems.** The 50 test questions (test_v4 q091-q120, test_v3 q071-q090). Three systems: hybrid + reranker with
no rewrite, with the teacher rewrite, and with the student v2 Q6_K rewrite. Each answer is written from that system's top 5
chunks in the final test.

**Answer model.** As in kvkk-rag's last version (answers_v4 / final): `gemini-3.8-flash`, temperature 0, default thinking,
system prompt v1, the same chunk headers. If two systems have the same top 5 in the same order, the request is identical; it
is made once and the answer is used for both.

**Measures.**

- **Correct (0/1).** 1 if the answer states the information in the gold evidence that answers the question, in any wording, and
  contradicts none of it. 0 if that information is missing, only partly given, wrong, or the answer is "no information". Extra
  correct detail does not matter. An answer supported by the chunks but without the gold information is 0.
- **Grounded (0/1).** 1 if every claim about the law or guides in the answer is supported by the five chunks it was given. 0 if
  one claim is not. Whether it answers the question does not matter. An answer that is only the "no information" sentence makes
  no claim: it has no grounded score, and the share is computed over the other answers.
- **No information.** Answers containing kvkk-rag's sentence "Bu konuda verilen metinlerde bilgi yok" (its own check). Answers
  consisting only of that sentence are also counted separately.

**Grader.** `gemini-3.8-flash`, temperature 0, one request per distinct answer, with the question, gold evidence, five chunks and
answer. The system name is not in the request and the order is shuffled (seed 42). Answers that are only the "no information"
sentence are scored 0 for correct by this rule, without a request. The grader is the same model that wrote the answers; this can
favour them, equally for the three systems. Human agreement is measured on the check below.

**Reading the results.** One question is 0.02. The three systems are compared in pairs on Correct, with the ids gained and lost and
an exact two-sided sign test. A net difference of 3 questions or fewer (<= 0.06) is noise. "Significant" only if p < 0.05.
The comparison is descriptive: retrieval results on these questions were known before.

**Human check.** 20 answers drawn at random (seed 42) from the distinct answers, in `results/final_v1/human_check.csv` with question,
evidence, answer and an empty score column (Correct, 0/1), without system name or grader score. `scripts/human_agreement.py` then
reports the agreement and Cohen's kappa.

**Budget.** All Gemini calls together stay under $2; the run stops before a call that could pass it.
