"""M3 compute and efficiency: training cost, data cost, latency and cost per question; model size vs quality vs latency.

Run: python scripts/efficiency_m3.py --tag v1

No LLM call and no GPU needed. Sources:
  training/records/train_record_*.json   training minutes, GPU, peak memory, trainable parameters (measured on Colab)
  training/records/colab_usage.csv       Colab compute units per session (reported by the user)
  training/records/llm_usage.csv         every data-generation LLM call (cost, latency)
  data/rewrites/...                      per-question rewrite latency of the students (Colab L4), teacher cost per call
  results/m3_<tag>/latency_retrieval.csv first-stage and reranker latency, measured by run_experiments_m3.py
  results/m3_<tag>/comparison.csv        Recall of every rewriter (make_table_m3.py)
Total parameters are counted by instantiating each model from its config on PyTorch's meta device (no weights);
they are fixed below and re-checked when the configs are in the local Hugging Face cache. LoRA adapter size is
**derived**: trainable parameters x 4 bytes (PEFT keeps the LoRA weights of a 4-bit model in fp32), not a file size.
Prices are assumptions, not invoices: Colab L4 at 1.4 CU/h and USD 0.10 per CU (Colab's pay-as-you-go list price).
Writes results/m3_<tag>/efficiency_*.csv, efficiency.md and figures/m3_<tag>/size_quality_latency.png.
"""
import argparse
import json
import statistics

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from tlqr import m3, paths
from tlqr.data import read_jsonl
from tlqr.plots import SERIES, TEXT_2, plt, save, setup
from tlqr.runinfo import figures_dir, run_dir, write_text

RECORDS = paths.ROOT / "training" / "records"
CU_PER_HOUR = 1.4
USD_PER_CU = 0.10
USD_PER_L4_HOUR = CU_PER_HOUR * USD_PER_CU
HF_IDS = {"kumru-2b": "vngrs-ai/Kumru-2B", "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
          "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct"}
TOTAL_PARAMS = {"kumru-2b": 2_375_138_304, "qwen3-4b": 4_022_468_096, "llama3.1-8b": 8_030_261_248}
TRAIN_RUNS = [("qlora_v1_kumru-2b", "kumru-2b", "v1"), ("qlora_v1_qwen3-4b", "qwen3-4b", "v1"),
              ("qlora_v1_llama3.1-8b", "llama3.1-8b", "v1"), ("qlora_v2_llama3.1-8b", "llama3.1-8b", "v2")]
LABEL = {"kumru-2b": "Kumru-2B", "qwen3-4b": "Qwen3-4B-Instruct-2507", "llama3.1-8b": "Llama-3.1-8B-Instruct"}
MODEL_OF = {"zs-llama": "llama3.1-8b", "v1-llama": "llama3.1-8b", "v2-llama": "llama3.1-8b", "zs-qwen": "qwen3-4b",
            "v1-qwen": "qwen3-4b", "zs-kumru": "kumru-2b", "v1-kumru": "kumru-2b"}
LABEL_OFFSET = {"v1-llama": (-10, 8), "v1-qwen": (8, -12)}   # keep the two close points' labels apart
HELDOUT_TEACHER_CALLS = 20    # first 20 teacher calls of 2026-10-16: a held-out set of kvkk-rewriter, not training data


def md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return lines


def pct(values, q: float) -> float:
    return float(np.percentile(values, q * 100))


def recount_params() -> dict:
    """Total parameters from the cached configs (meta device); {} when transformers or a config is missing."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        return {}
    out = {}
    for key, hf in HF_IDS.items():
        try:
            cfg = AutoConfig.from_pretrained(hf, local_files_only=True)
        except OSError:
            continue
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
        out[key] = sum(p.numel() for p in model.parameters())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out, fig_out = run_dir(args.tag, "m3"), figures_dir(args.tag, "m3")

    counted = recount_params()
    for k, v in counted.items():
        assert v == TOTAL_PARAMS[k], f"{k}: {v} parameters counted, {TOTAL_PARAMS[k]} expected"

    # --- training --------------------------------------------------------------------------------------------
    colab = pd.read_csv(RECORDS / "colab_usage.csv")
    cu_v1 = float(colab.loc[colab.notebook == "notebooks/02_qlora.ipynb", "compute_units"].sum())
    cu_v2 = float(colab.loc[colab.notebook == "notebooks/04_qlora_v2.ipynb", "compute_units"].sum())
    train = []
    for name, model, version in TRAIN_RUNS:
        r = json.loads((RECORDS / f"train_record_{name}.json").read_text(encoding="utf-8"))
        total = TOTAL_PARAMS[model]
        train.append({"run": f"{LABEL[model]} {version}", "GPU": r["gpu"], "pairs (train / val)": f"{r['train_n']} / {r['val_n']}",
                      "epochs / steps": f"{r['config']['epochs']} / {r['steps']}",
                      "adapter used": f"epoch {r['best_epoch']} (best val)" if "best_epoch" in r else "epoch 3 (last)",
                      "train min": round(r["train_min"], 1), "peak VRAM GB": r["peak_gpu_gb"],
                      "trainable params": f"{r['trainable_params']:,}", "total params (base)": f"{total:,}",
                      "trainable %": f"{100 * r['trainable_params'] / total:.2f}",
                      "adapter MB (derived)": f"{r['trainable_params'] * 4 / 1e6:.0f}",
                      "train cost USD (L4 time)": f"{r['train_min'] / 60 * USD_PER_L4_HOUR:.3f}"})
    train = pd.DataFrame(train)

    # --- data generation ---------------------------------------------------------------------------------------
    usage = pd.read_csv(RECORDS / "llm_usage.csv")
    usage["day"] = usage.date.str[:10]
    t16 = usage[(usage.day == "2026-10-16") & (usage.purpose == "teacher_rewrite")].sort_values("date")
    heldout_idx = t16.index[:HELDOUT_TEACHER_CALLS]
    data_use = usage.drop(index=heldout_idx)
    v1 = data_use[data_use.day < "2026-10-16"]
    v2 = data_use[data_use.day == "2026-10-16"]
    data_rows = []
    for label, part in (("pairs_v1 (pilot, questions, teacher rewrites)", v1),
                        ("pairs_v2 increment (questions, teacher rewrites)", v2)):
        for purpose, g in part.groupby("purpose"):
            data_rows.append({"part": label, "step": purpose, "calls": len(g), "input tokens": int(g.input_tokens.sum()),
                              "output tokens": int(g.output_tokens.sum()), "USD": round(g.cost_usd.sum(), 3)})
    data = pd.DataFrame(data_rows)
    data_total = round(data_use.cost_usd.sum(), 3)

    # --- latency and cost per question ----------------------------------------------------------------------------
    teacher_dev = read_jsonl(paths.REWRITES_DEV)
    teacher_usd = statistics.mean(r["cost_usd"] for r in teacher_dev)
    teacher_lat = data_use.loc[data_use.purpose == "teacher_rewrite", "latency_s"].to_numpy()
    lat = [{"system": "Gemini teacher rewrite", "stage": "rewrite", "hardware": "Gemini API (gemini-3.8-flash), home connection",
            "measured on": f"{len(teacher_lat)} training-data teacher calls", "p50 s": round(pct(teacher_lat, .5), 2),
            "p95 s": round(pct(teacher_lat, .95), 2), "USD per question": f"{teacher_usd:.5f} (per call, logged)"}]
    student_lat = {}
    for key in ("zs-llama", "v1-llama", "v2-llama", "zs-qwen", "v1-qwen", "zs-kumru", "v1-kumru"):
        x = np.array([r["latency_s"] for r in read_jsonl(m3.REWRITERS[key]["file"])])
        student_lat[key] = x
        usd = x.mean() / 3600 * USD_PER_L4_HOUR
        lat.append({"system": m3.REWRITERS[key]["label"], "stage": "rewrite",
                    "hardware": "Colab NVIDIA L4, bf16, batch 1", "measured on": "50 dev questions",
                    "p50 s": round(pct(x, .5), 2), "p95 s": round(pct(x, .95), 2),
                    "USD per question": f"{usd:.5f} (L4 time at full use)"})
    lr = pd.read_csv(out / "latency_retrieval.csv") if (out / "latency_retrieval.csv").exists() else pd.DataFrame()
    stage_name = {"first-stage-fuse": "first stage: BM25 + e5, question + rewrite, RRF",
                  "rerank-question": "reranker: question (30 pairs) - E-06 / E-10",
                  "rerank-mean": "reranker: question and rewrite (60 pairs) - E-11",
                  "rerank-concat": "reranker: question + rewrite (30 pairs) - E-11b"}
    for (stage, hw), g in (lr.groupby(["stage", "hardware"], sort=False) if len(lr) else []):
        lat.append({"system": stage_name.get(stage, stage), "stage": "retrieval", "hardware": f"local {hw}",
                    "measured on": f"{len(g)} dev questions", "p50 s": round(pct(g.latency_s, .5), 3),
                    "p95 s": round(pct(g.latency_s, .95), 3), "USD per question": "own hardware (not priced)"})
    lat = pd.DataFrame(lat)

    # --- size vs quality vs latency -------------------------------------------------------------------------------
    comp = pd.read_csv(out / "comparison.csv")
    summary = pd.read_csv(out / "summary.csv").set_index("system")
    sql = []
    for key, r in m3.REWRITERS.items():
        size = "API (undisclosed)" if key == "teacher" else f"{TOTAL_PARAMS[MODEL_OF[key]] / 1e9:.2f}"
        p50 = round(pct(teacher_lat, .5), 2) if key == "teacher" else round(pct(student_lat[key], .5), 2)
        p95 = round(pct(teacher_lat, .95), 2) if key == "teacher" else round(pct(student_lat[key], .95), 2)
        sql.append({"rewriter": r["label"], "kind": r["kind"], "params (B)": size,
                    "rw R@5": f"{summary.loc[f'{key}/rw', 'R@5']:.2f}", "fuse R@5": f"{summary.loc[f'{key}/fuse', 'R@5']:.2f}",
                    "pipe R@5": f"{summary.loc[f'{key}/pipe', 'R@5']:.2f}", "pool R@30": f"{summary.loc[f'{key}/fuse', 'R@30']:.2f}",
                    "rewrite p50 / p95 s": f"{p50} / {p95}",
                    "latency hardware": "Gemini API" if key == "teacher" else "Colab L4"})
    sql = pd.DataFrame(sql)

    for name, df in (("efficiency_training", train), ("efficiency_data", data), ("efficiency_latency", lat),
                     ("size_quality_latency", sql)):
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")

    # --- figure: rewrite latency vs fuse R@5 -----------------------------------------------------------------------
    setup()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    color = {"kumru-2b": SERIES[1], "qwen3-4b": SERIES[3], "llama3.1-8b": SERIES[0]}
    for model in ("kumru-2b", "qwen3-4b", "llama3.1-8b"):
        for key in [k for k, v in MODEL_OF.items() if v == model]:
            x, y = np.median(student_lat[key]), summary.loc[f"{key}/fuse", "R@5"]
            filled = not key.startswith("zs")
            ax.plot([x], [y], marker="o", ms=9, mfc=color[model] if filled else "white", mec=color[model], mew=2,
                    ls="none", label=f"{LABEL[model]} ({TOTAL_PARAMS[model] / 1e9:.1f}B)" if key.startswith("zs") else None)
            dx, dy = LABEL_OFFSET.get(key, (8, -3))
            ax.annotate(key, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=TEXT_2)
    for s, ls, lab in (("teacher/fuse", "--", "teacher (Gemini API, p50 "
                                                f"{pct(teacher_lat, .5):.1f} s, off this axis)"),
                       ("question/hybrid", ":", "no rewrite (E-04)")):
        ax.axhline(summary.loc[s, "R@5"], color=TEXT_2, lw=1, ls=ls)
        ax.text(0.02, summary.loc[s, "R@5"] + 0.008, lab, fontsize=8, color=TEXT_2,
                transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.set_xlabel("rewrite latency p50, s (Colab L4, log scale)")
    ax.set_ylabel("fuse Recall@5 (dev)")
    ax.set_title("Student size, latency and quality (hollow: zero-shot, filled: QLoRA)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, fig_out / "size_quality_latency.png")

    lines = [f"# M3 compute and efficiency (run m3_{args.tag})", "",
             "## Training (Colab NVIDIA L4)", "",
             "Adapter MB is **derived** (trainable parameters x 4 bytes, fp32 LoRA weights), not a measured file size. "
             "Total parameters: counted from each model's config on the meta device. Training cost: training minutes "
             f"at USD {USD_PER_L4_HOUR:.2f} per L4 hour ({CU_PER_HOUR} CU/h x USD {USD_PER_CU:.2f}/CU, list price, an "
             f"assumption). Billed Colab sessions, as reported: v1 (three models, training and dev rewrites) {cu_v1:g} CU "
             f"= USD {cu_v1 * USD_PER_CU:.2f}; v2 {cu_v2:g} CU = USD {cu_v2 * USD_PER_CU:.2f}, a session that also did "
             "work outside M3 (held-out rewrites of the earlier project and a GGUF export), so it is an upper bound.", ""]
    lines += md(train)
    lines += ["", "## Training data generation (gemini-3.8-flash)", "",
              f"From the per-call log. Total for the training data: **USD {data_total:.3f}** "
              f"({data_total / 1347:.4f} per pair of pairs_v2). The 20 held-out teacher calls of the earlier project "
              "(USD 0.071) are left out.", ""]
    lines += md(data)
    lines += ["", "## Latency and cost per question", "",
              "**The rows are measured on different hardware and are not directly comparable**: the teacher over the "
              "Gemini API from a home connection (network and thinking time included), the students on a Colab L4 "
              "(generate() only, model already loaded), the retrieval and reranker on this machine's GPU and CPU. "
              "Student cost per question assumes a fully used L4 hour; an L4 is billed per started hour "
              f"(USD {USD_PER_L4_HOUR:.2f}), so a small batch costs a whole hour (kvkk-rewriter: a student is cheaper "
              f"than the teacher only above about {USD_PER_L4_HOUR / teacher_usd:.0f} questions per started hour).", ""]
    lines += md(lat)
    lines += ["", "## Model size vs quality vs latency (dev)", "",
              "Quality from this repository's pipeline (BM25 Snowball + e5; pipe = with the reranker). Latency of the "
              "rewrite step only, on the hardware named.", ""]
    lines += md(sql)
    write_text(out / "efficiency.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
