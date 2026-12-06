#!/usr/bin/env bash
# Unit tests: the simulator, the TraceLab converter, and, if vLLM is installed
# (Linux), the policy and the slow disk tier driven through vLLM itself.
# CPU only, about 15 s.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. "${PY:-.venv/bin/python}" -m pytest tests -q
