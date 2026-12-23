"""Build the one file to upload to Colab: notebooks/dpo.ipynb with the code and data it needs inside it.

Run: python scripts/make_colab.py [--gpu A100]  ->  colab/dpo_colab.ipynb or colab/dpo_colab_a100.ipynb (git-ignored; they
hold corpus text). The A100 version differs only in the GPU check, its Drive folder, the zip name and the v2 check limit.
Evaluation files go in without their evidence: only id and question. Needs data/dpo/{pairs,pool}.jsonl.
"""
import argparse
import base64
import io
import json
import sys
import zipfile

import _bootstrap  # noqa: F401

from tlqr import paths
from tlqr.data import read_jsonl
from tlqr.runinfo import git_commit

PLACEHOLDER = "BUNDLE = \"\""
# (text in the L4 template, text in the A100 notebook); fewer v2 rewrites repeat word for word on another GPU type
A100 = [("**L4 GPU**", "**A100 GPU**"), ('assert "L4" in gpu, f"choose the L4 GPU', 'assert "A100" in gpu, f"choose the A100 GPU'),
        ('OUT = MY / "turkish-legal-query-rewriter/dpo_v1"', 'OUT = MY / "turkish-legal-query-rewriter/dpo_v1_a100"'),
        ("turkish-legal-query-rewriter/dpo_v1/", "turkish-legal-query-rewriter/dpo_v1_a100/"),
        ("assert same >= 30", "assert same >= 15"), ("dpo_v1_results.zip", "dpo_v1_a100_results.zip"),
        ("`colab/dpo_colab.ipynb`", "`colab/dpo_colab_a100.ipynb`")]
FILES = ["requirements-colab.txt", "data/prompts/teacher_rewrite_system.txt", "data/train/pairs_v2.jsonl",
         "data/dpo/pairs.jsonl", "data/dpo/pool.jsonl", "training/qlora.py", "training/student.py", "training/dpo.py",
         "training/records/train_record_qlora_v2_llama3.1-8b.json",
         "data/rewrites/students/rewrites_qlora_v2_llama3.1-8b_dev_v1.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=["L4", "A100"], default="L4")
    gpu = ap.parse_args().gpu
    root = paths.ROOT
    git = git_commit()
    if git["dirty"]:
        sys.exit("commit first: the notebook records the commit it was built from")
    if not json.loads((root / "data/dpo/summary.json").read_text(encoding="utf-8"))["train_dpo"]:
        sys.exit("too few pairs: no DPO training (docs/dpo_rule.md)")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in FILES + [p.relative_to(root).as_posix() for p in sorted((root / "tlqr").glob("*.py"))]:
            z.write(root / f, f)
        for name in ("dev", "test_v3", "test_v4"):
            rows = [{"id": q["id"], "question": q["question"]} for q in read_jsonl(paths.EVAL / f"{name}.jsonl")]
            z.writestr(f"questions/{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        z.writestr("COMMIT", git["commit"])
    nb = json.loads((root / "notebooks/dpo.ipynb").read_text(encoding="utf-8"))
    if gpu == "A100":
        for old, new in A100:
            n = 0
            for c in nb["cells"]:
                text = "".join(c["source"])
                n += text.count(old)
                c["source"] = text.replace(old, new).splitlines(True)
            assert n, f"not in the template: {old}"
    hits = 0
    for c in nb["cells"]:
        text = "".join(c["source"])
        if PLACEHOLDER in text:
            hits += 1
            c["source"] = text.replace(PLACEHOLDER, f'BUNDLE = "{base64.b64encode(buf.getvalue()).decode()}"').splitlines(True)
    assert hits == 1
    out = root / ("colab/dpo_colab.ipynb" if gpu == "L4" else "colab/dpo_colab_a100.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"{out}  {out.stat().st_size / 1e6:.2f} MB, commit {git['commit'][:7]}")


if __name__ == "__main__":
    main()
