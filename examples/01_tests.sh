#!/usr/bin/env bash
# Unit tests: the simulator, the TraceLab converter, and, if vLLM is installed
# (Linux), the policy and the slow disk tier driven through vLLM itself.
# CPU only, a few seconds. Expected: "55 passed" without vLLM, "70 passed" with it.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
"$PY" -c "import vllm" 2>/dev/null ||
  echo "vLLM not installed: skipping the policy and disk-tier tests (Linux only)"
PYTHONPATH=. "$PY" -m pytest tests -q
