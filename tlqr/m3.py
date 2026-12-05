"""M3 systems: rewriters (where each cached rewrite file comes from) and the retrieval stages they are scored with.

A system is "<rewriter>/<stage>":
  rw       hybrid (BM25 Snowball + e5, RRF) over the rewrite alone
  fuse     hybrid over the question and the rewrite (4 lists), as E-05
  pipe     the top 30 of fuse, reranked by bge-reranker-v2-m3 scoring the question (kvkk-rag's final pipeline)
  mean     the top 30 of fuse, reranked by the mean of the question's and the rewrite's reranker scores (E-11)
  concat   the top 30 of fuse, reranked by the score of question + " " + rewrite (E-11b)
plus the question alone: "question/hybrid" (= E-04) and "question/pipe" (top 30 of E-04, reranked).
Every ranking is 30 long; R@30 of a reranked system equals R@30 of its pool. No LLM is called: every rewrite is
read from a cached file.
"""
from tlqr import paths
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF, TOP

STUDENTS_DIR = paths.DATA / "rewrites" / "students"
RERANK_STAGES = ("pipe", "mean", "concat")

# key -> where the rewrites come from. size_b: parameters in billions (counted from each model's config
# on the meta device, see scripts/efficiency_m3.py); file: cached dev rewrites (no LLM call).
REWRITERS = {
    "teacher": dict(label="Gemini teacher", model="gemini-3.8-flash", kind="teacher", size_b=None,
                    file=paths.REWRITES_DEV, note="API, default thinking, temperature 0"),
    "zs-llama": dict(label="Llama-3.1-8B zero-shot", model="Llama-3.1-8B-Instruct", kind="zero-shot", size_b=8.03,
                     file=STUDENTS_DIR / "rewrites_zs_llama3.1-8b_dev_v1.jsonl", note="bf16, greedy"),
    "zs-qwen": dict(label="Qwen3-4B zero-shot", model="Qwen3-4B-Instruct-2507", kind="zero-shot", size_b=4.02,
                    file=STUDENTS_DIR / "rewrites_zs_qwen3-4b_dev_v1.jsonl", note="bf16, greedy"),
    "zs-kumru": dict(label="Kumru-2B zero-shot", model="Kumru-2B", kind="zero-shot", size_b=2.38,
                     file=STUDENTS_DIR / "rewrites_zs_kumru-2b_dev_v1.jsonl", note="bf16, greedy"),
    "v1-llama": dict(label="Llama-3.1-8B QLoRA v1", model="Llama-3.1-8B-Instruct", kind="qlora", size_b=8.03,
                     file=STUDENTS_DIR / "rewrites_qlora_v1_llama3.1-8b_dev_v1.jsonl",
                     note="pairs_v1 (966 train), last epoch, merged bf16"),
    "v1-qwen": dict(label="Qwen3-4B QLoRA v1", model="Qwen3-4B-Instruct-2507", kind="qlora", size_b=4.02,
                    file=STUDENTS_DIR / "rewrites_qlora_v1_qwen3-4b_dev_v1.jsonl",
                    note="pairs_v1 (966 train), last epoch, merged bf16"),
    "v1-kumru": dict(label="Kumru-2B QLoRA v1", model="Kumru-2B", kind="qlora", size_b=2.38,
                     file=STUDENTS_DIR / "rewrites_qlora_v1_kumru-2b_dev_v1.jsonl",
                     note="pairs_v1 (966 train), last epoch, merged bf16"),
    "v2-llama": dict(label="Llama-3.1-8B QLoRA v2", model="Llama-3.1-8B-Instruct", kind="qlora", size_b=8.03,
                     file=STUDENTS_DIR / "rewrites_qlora_v2_llama3.1-8b_dev_v1.jsonl",
                     note="pairs_v2 (1,347 pairs: 1,284 train / 63 val), best-val epoch 2, merged bf16"),
}
E11_REWRITERS = ("teacher", "v2-llama")


def systems() -> list[str]:
    out = ["question/hybrid", "question/pipe"]
    for r in REWRITERS:
        out += [f"{r}/rw", f"{r}/fuse", f"{r}/pipe"]
        if r in E11_REWRITERS:
            out += [f"{r}/mean", f"{r}/concat"]
    return out


def split(system: str) -> tuple[str, str]:
    rewriter, stage = system.split("/")
    return rewriter, stage


RERANK = "bge-reranker-v2-m3"
POOL = f"top-{TOP} of the fuse ranking"
BASE = f"{CHUNK_SIZE}/{CHUNK_OVERLAP}-word chunks; RRF k={K_RRF}, top-{DEPTH} per list"

# the M3 experiments: Exp-ID -> system. E-01..E-05 are M2's, re-run unchanged (tlqr.experiments).
EXPERIMENTS = [
    dict(id="E-06", system="teacher/pipe", model=f"E-05 + {RERANK}",
         config=f"{BASE}; {POOL} (question + teacher rewrite), reranked by score(question, chunk)",
         note="kvkk-rag's final pipeline with the Gemini teacher rewrite (cached)."),
    dict(id="E-07", system="zs-llama/fuse", model="BM25 (Snowball) + e5 + Llama-3.1-8B-Instruct zero-shot rewrite",
         config=f"{BASE}; 4 lists (question and rewrite, each BM25 + e5)",
         note="Teacher prompt, bf16, greedy; cached Colab L4 rewrites."),
    dict(id="E-08", system="v1-llama/fuse", model="BM25 (Snowball) + e5 + QLoRA student v1 (Llama-3.1-8B)",
         config=f"{BASE}; 4 lists; student: QLoRA r=16 all-linear, 3 epochs on 966 train pairs, last epoch",
         note="Cached Colab L4 rewrites (adapter merged into bf16)."),
    dict(id="E-09", system="v2-llama/fuse", model="BM25 (Snowball) + e5 + QLoRA student v2 (Llama-3.1-8B)",
         config=f"{BASE}; 4 lists; student: QLoRA r=16 all-linear, 3 epochs on 1,347 pairs (1,284 train / 63 val), "
                "best-val epoch (2)",
         note="Cached Colab L4 rewrites (adapter merged into bf16)."),
    dict(id="E-10", system="v2-llama/pipe", model=f"E-09 + {RERANK}",
         config=f"{BASE}; {POOL} (question + v2 rewrite), reranked by score(question, chunk)",
         note="Full pipeline with student v2."),
    dict(id="E-11-T", system="teacher/mean", model=f"E-05 + {RERANK} (question and rewrite)",
         config=f"{BASE}; {POOL}, reranked by (score(question, chunk) + score(rewrite, chunk)) / 2",
         note="E-11 with the teacher rewrite; compared with E-06."),
    dict(id="E-11-S", system="v2-llama/mean", model=f"E-09 + {RERANK} (question and rewrite)",
         config=f"{BASE}; {POOL}, reranked by (score(question, chunk) + score(rewrite, chunk)) / 2",
         note="E-11 with the student v2 rewrite; compared with E-10."),
    dict(id="E-11b-T", system="teacher/concat", model=f"E-05 + {RERANK} (question + rewrite as one query)",
         config=f"{BASE}; {POOL}, reranked by score(question + ' ' + rewrite, chunk)",
         note="Variant, not part of the E-11 decision rule."),
    dict(id="E-11b-S", system="v2-llama/concat", model=f"E-09 + {RERANK} (question + rewrite as one query)",
         config=f"{BASE}; {POOL}, reranked by score(question + ' ' + rewrite, chunk)",
         note="Variant, not part of the E-11 decision rule."),
]
BY_ID = {e["id"]: e for e in EXPERIMENTS}
# M2 experiments that are also M3 systems (checked to be identical in every run)
M2_ALIASES = {"E-04": "question/hybrid", "E-05": "teacher/fuse"}
