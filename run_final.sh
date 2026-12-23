#!/usr/bin/env bash
# Rebuild and check the final stage (DPO, answer evaluation) from the committed files (Linux, macOS, Git Bash on Windows).
# Usage: ./run_final.sh
# Recomputes every DPO dev and test score from the saved rewrites, compares them with results/final_v1/, and rewrites the tables
# and figures. It trains nothing, calls no LLM and reads no API key. How the committed files were made: README, "Final stage".
set -euo pipefail
cd "$(dirname "$0")"

if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=$(command -v python3 || command -v python); fi

echo "=== 1/5 download corpus";          "$PY" scripts/download_corpus.py
echo "=== 2/5 clean corpus";             "$PY" scripts/extract_corpus.py
echo "=== 3/5 unit tests";               "$PY" -m pytest -q
echo "=== 4/5 recompute DPO scores";     "$PY" scripts/run_dpo.py check
echo "=== 5/5 tables and figures";       "$PY" scripts/report_final.py
echo "Done: results/final_v1/report.md, figures/final_v1/"
