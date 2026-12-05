"""Produce every M3 result, table and figure with one command (same steps as run_m3.sh).

Run from anywhere: python scripts/run_m3.py [--tag vN] [--device cpu|cuda] [--latency-devices cuda cpu] [--skip-tests]

Steps: download and check the corpus, clean it, run the unit tests, check the M3 data files against
data/train/MANIFEST.json, run E-01..E-11 and the comparison systems on the development set, check the numbers
against M2 and kvkk-rewriter, write the experiment table and the E-11 decision, the error and bias analysis with
the figures, and the efficiency tables. Results go to results/m3_<tag>/ and figures/m3_<tag>/; the default tag is
the next free vN, so an existing run is never overwritten. A new run is then compared with results/m3_v1.
No LLM is called and no API key is read: every rewrite comes from a cached file. Training is not repeated here
(notebooks/m3_students.ipynb, on Colab). The reranker (bge-reranker-v2-m3, 568M parameters) is fast on a GPU and
slow on a CPU; see README.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from tlqr import paths
from tlqr.runinfo import next_tag, run_dir

SCRIPTS = Path(__file__).resolve().parent


def step(title: str, *cmd: str) -> None:
    print(f"\n=== {title}", flush=True)
    subprocess.run([sys.executable, *cmd], cwd=paths.ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--latency-devices", nargs="*", default=None,
                        help="devices to time the reranker on (default: the run device; e.g. cuda cpu)")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    tag = args.tag or next_tag("m3")
    if run_dir(tag, "m3").exists():
        sys.exit(f"{run_dir(tag, 'm3')} exists; results are never overwritten. Use a new --tag.")
    device = ["--device", args.device] if args.device else []
    latency = ["--latency-devices", *args.latency_devices] if args.latency_devices is not None else []

    step("1/8 download corpus", str(SCRIPTS / "download_corpus.py"))
    step("2/8 clean corpus", str(SCRIPTS / "extract_corpus.py"))
    if not args.skip_tests:
        step("3/8 unit tests", "-m", "pytest", "-q")
    step(f"4/8 experiments E-01..E-11 and comparison systems (tag {tag})", str(SCRIPTS / "run_experiments_m3.py"),
         "--tag", tag, *device, *latency)
    step("5/8 reproduction check (M2 and kvkk-rewriter)", str(SCRIPTS / "check_reproduction_m3.py"), "--tag", tag, *device)
    step("6/8 experiment table and E-11 decision", str(SCRIPTS / "make_table_m3.py"), "--tag", tag)
    step("7/8 error and bias analysis, figures", str(SCRIPTS / "error_analysis_m3.py"), "--tag", tag)
    step("8/8 compute and efficiency", str(SCRIPTS / "efficiency_m3.py"), "--tag", tag)
    step("compare with results/m3_v1", str(SCRIPTS / "compare_runs.py"), "--tag", tag, "--against", "v1", "--milestone", "m3")
    print(f"\nDone: results/m3_{tag}/ and figures/m3_{tag}/")


if __name__ == "__main__":
    main()
