# E-11 decision (run m3_v1)

Rule: `docs/m3_e11_rule.md`, committed before any E-11 run. Δ = R@5(E-11) − R@5(baseline) over the 50 development questions; Δ ≥ +0.06 improvement, Δ ≤ −0.06 worse, otherwise noise.

| Comparison | Baseline R@5 | E-11 R@5 | Δ R@5 | Verdict | Δ R@1 | Δ R@3 | Δ R@10 | Gained at R@5 | Lost at R@5 | Sign test p |
|---|---|---|---|---|---|---|---|---|---|---|
| E-11-T vs E-06 | 0.86 | 0.82 | -0.040 | noise (no difference claimed) | +0.06 | +0.06 | -0.02 | q007, q029 | q008, q014, q019, q048 | 0.69 |
| E-11-S vs E-10 | 0.84 | 0.78 | -0.060 | worse | -0.02 | -0.05 | -0.02 | q007, q029 | q004, q018, q019, q040, q048 | 0.45 |
| E-11b-T vs E-06 | 0.86 | 0.80 | -0.060 | (not decided) worse | +0.05 | +0.04 | -0.06 | q001, q007, q029 | q009, q014, q018, q019, q040, q048 | 0.51 |
| E-11b-S vs E-10 | 0.84 | 0.76 | -0.080 | (not decided) worse | -0.10 | -0.11 | -0.02 | q001, q007, q029 | q004, q009, q013, q018, q019, q046, q048 | 0.34 |

Neither comparison is an improvement: **no claim that E-11 improves the reranking**. Worse: E-11-S.

R@30 is identical to the baseline in every comparison (same pool; checked in the run).
