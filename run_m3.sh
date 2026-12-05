#!/usr/bin/env bash
# Produce every M3 result, table and figure with one command (Linux, macOS, Git Bash on Windows).
# Same steps as `python scripts/run_m3.py`. Usage: ./run_m3.sh [tag] [device] [latency devices...]
#   tag              results go to results/m3_<tag>/ and figures/m3_<tag>/ (default: next free vN; never overwrites)
#   device           cpu or cuda (default: cuda if available)
#   latency devices  where to time the reranker (default: the run device), e.g. "cuda cpu"
# No LLM is called and no API key is read: every rewrite is cached. The reranker is fast on a GPU, slow on a CPU.
set -euo pipefail
cd "$(dirname "$0")"

# use the repository's virtual environment if there is one
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=$(command -v python3 || command -v python); fi

TAG=${1:-}
if [ -z "$TAG" ]; then
  n=1; while [ -e "results/m3_v$n" ]; do n=$((n + 1)); done; TAG="v$n"
fi
if [ -e "results/m3_$TAG" ]; then echo "results/m3_$TAG exists; results are never overwritten" >&2; exit 1; fi
DEVICE=()
if [ -n "${2:-}" ]; then DEVICE=(--device "$2"); fi
LATENCY=()
if [ $# -gt 2 ]; then LATENCY=(--latency-devices "${@:3}"); fi

echo "=== 1/8 download corpus";              "$PY" scripts/download_corpus.py
echo "=== 2/8 clean corpus";                 "$PY" scripts/extract_corpus.py
echo "=== 3/8 unit tests";                   "$PY" -m pytest -q
echo "=== 4/8 experiments ($TAG)";           "$PY" scripts/run_experiments_m3.py --tag "$TAG" ${DEVICE[@]+"${DEVICE[@]}"} ${LATENCY[@]+"${LATENCY[@]}"}
echo "=== 5/8 reproduction check";           "$PY" scripts/check_reproduction_m3.py --tag "$TAG" ${DEVICE[@]+"${DEVICE[@]}"}
echo "=== 6/8 experiment table, E-11";       "$PY" scripts/make_table_m3.py --tag "$TAG"
echo "=== 7/8 error analysis, figures";      "$PY" scripts/error_analysis_m3.py --tag "$TAG"
echo "=== 8/8 compute and efficiency";       "$PY" scripts/efficiency_m3.py --tag "$TAG"
echo "=== compare with results/m3_v1";       "$PY" scripts/compare_runs.py --tag "$TAG" --against v1 --milestone m3
echo "Done: results/m3_$TAG/ and figures/m3_$TAG/"
