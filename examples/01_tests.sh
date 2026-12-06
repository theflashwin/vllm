#!/usr/bin/env bash
# Unit tests: the simulator, the TraceLab converter, the slow-disk tier, and
# the eviction policy driven through vLLM's real CPUOffloadingManager.
# CPU only, about 15 s. test_vllm_policy.py and test_slow_disk.py need vLLM
# 0.31.0 (requirements-live.txt, Linux). Without vLLM, run:
#   PYTHONPATH=. .venv/bin/python -m pytest tests/test_sim.py tests/test_tracelab.py
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
PYTHONPATH=. "$PY" -m pytest tests -q
