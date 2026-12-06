#!/usr/bin/env bash
# Unit tests: the simulator, the TraceLab converter, the slow-disk tier, and
# the eviction policy driven through vLLM's real CPUOffloadingManager.
# CPU only, about 15 s. The last two files need vLLM installed; without it,
# run only tests/test_sim.py and tests/test_tracelab.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
PYTHONPATH=. "$PY" -m pytest tests -q
