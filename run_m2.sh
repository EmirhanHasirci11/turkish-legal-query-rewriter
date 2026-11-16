#!/usr/bin/env bash
# Produce every M2 result, table and figure with one command (Linux, macOS, Git Bash on Windows).
# Same steps as `python scripts/run_m2.py`. Usage: ./run_m2.sh [tag] [device]
#   tag     results go to results/m2_<tag>/ and figures/m2_<tag>/ (default: next free vN; never overwrites)
#   device  cpu or cuda (default: cuda if available)
# No LLM is called and no API key is read.
set -euo pipefail
cd "$(dirname "$0")"

# use the repository's virtual environment if there is one
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=$(command -v python3 || command -v python); fi

TAG=${1:-}
if [ -z "$TAG" ]; then
  n=1; while [ -e "results/m2_v$n" ]; do n=$((n + 1)); done; TAG="v$n"
fi
if [ -e "results/m2_$TAG" ]; then echo "results/m2_$TAG exists; results are never overwritten" >&2; exit 1; fi
DEVICE=()
if [ -n "${2:-}" ]; then DEVICE=(--device "$2"); fi

echo "=== 1/8 download corpus";      "$PY" scripts/download_corpus.py
echo "=== 2/8 clean corpus";         "$PY" scripts/extract_corpus.py
echo "=== 3/8 unit tests";           "$PY" -m pytest -q
echo "=== 4/8 experiments ($TAG)";   "$PY" scripts/run_experiments.py --tag "$TAG" ${DEVICE[@]+"${DEVICE[@]}"}
echo "=== 5/8 reproduction check";   "$PY" scripts/check_reproduction.py --tag "$TAG" ${DEVICE[@]+"${DEVICE[@]}"}
echo "=== 6/8 experiment table";     "$PY" scripts/make_table.py --tag "$TAG"
echo "=== 7/8 exploratory analysis"; "$PY" scripts/eda.py --tag "$TAG"
echo "=== 8/8 error analysis";       "$PY" scripts/error_analysis.py --tag "$TAG"
echo "=== compare with results/m2_v1"; "$PY" scripts/compare_runs.py --tag "$TAG" --against v1
echo "Done: results/m2_$TAG/ and figures/m2_$TAG/"
