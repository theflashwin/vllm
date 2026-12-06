#!/usr/bin/env bash
# Regenerate every table and figure in the report's evaluation from the
# recorded runs in results/live/. CPU only, about 15 s.
#
# The output is deterministic: afterwards, `git status --short paper` should
# print nothing. Any change means the results differ from the report's.
set -euo pipefail
cd "$(dirname "$0")/.."
"${PY:-.venv/bin/python}" analysis/paper_tables.py
git status --short paper 2>/dev/null || true
