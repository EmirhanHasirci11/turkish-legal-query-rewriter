"""Produce every M2 result, table and figure with one command (same steps as run_m2.sh).

Run from anywhere: python scripts/run_m2.py [--tag vN] [--device cpu|cuda] [--skip-tests]

Steps: download and check the corpus, clean it, run the unit tests, run E-01..E-05 on the development set,
check the numbers against kvkk-rag, write the experiment table, the exploratory analysis and the error analysis.
Results go to results/m2_<tag>/ and figures/m2_<tag>/; the default tag is the next free vN, so an existing run
is never overwritten. A new run is then compared with results/m2_v1 (scripts/compare_runs.py).
No LLM is called and no API key is read.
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
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    tag = args.tag or next_tag()
    if run_dir(tag).exists():
        sys.exit(f"{run_dir(tag)} exists; results are never overwritten. Use a new --tag.")
    device = ["--device", args.device] if args.device else []

    step("1/8 download corpus", str(SCRIPTS / "download_corpus.py"))
    step("2/8 clean corpus", str(SCRIPTS / "extract_corpus.py"))
    if not args.skip_tests:
        step("3/8 unit tests", "-m", "pytest", "-q")
    step(f"4/8 experiments E-01..E-05 (tag {tag})", str(SCRIPTS / "run_experiments.py"), "--tag", tag, *device)
    step("5/8 reproduction check", str(SCRIPTS / "check_reproduction.py"), "--tag", tag, *device)
    step("6/8 experiment table", str(SCRIPTS / "make_table.py"), "--tag", tag)
    step("7/8 exploratory analysis", str(SCRIPTS / "eda.py"), "--tag", tag)
    step("8/8 error analysis", str(SCRIPTS / "error_analysis.py"), "--tag", tag)
    step("compare with results/m2_v1", str(SCRIPTS / "compare_runs.py"), "--tag", tag, "--against", "v1")
    print(f"\nDone: results/m2_{tag}/ and figures/m2_{tag}/")


if __name__ == "__main__":
    main()
