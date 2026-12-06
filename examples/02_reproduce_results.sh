#!/usr/bin/env bash
# Regenerate every table and figure in the report's evaluation from the
# recorded runs in results/live/. CPU only, about 15 s.
#
# The output is deterministic with the pinned numpy and matplotlib: the script
# ends with "OK" if every regenerated file is identical to the committed one.
set -euo pipefail
cd "$(dirname "$0")/.."
"${PY:-.venv/bin/python}" analysis/paper_tables.py
if git diff --quiet -- paper 2>/dev/null; then
  echo "OK: the tables and figures match the report"
else
  echo "DIFFERS: changed files below"
  git status --short -- paper
fi
