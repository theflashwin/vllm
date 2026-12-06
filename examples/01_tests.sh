#!/usr/bin/env bash
# Unit tests: the simulator, the TraceLab converter, and, if vLLM is installed
# (Linux), the policy and the slow disk tier driven through vLLM itself.
# CPU only, a few seconds. Expected: "55 passed" without vLLM (the header
# says which files were skipped), 70 passed with it.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. "${PY:-.venv/bin/python}" -m pytest tests -q
