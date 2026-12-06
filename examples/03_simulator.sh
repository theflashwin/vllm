#!/usr/bin/env bash
# LRU against our eviction policy (reuse_evict) in the trace-driven simulator,
# on the live70 trace with the paper's GPU cache size and GPU admission
# modeled. Prints resume TTFT percentiles and where resumed KV came from
# (GPU, CPU tier, disk, recomputed). CPU only, about 10 s.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. uv run -q --no-project --python 3.12 python -m kvplace.sim \
  traces/live/live70_ts0.35.jsonl \
  --policies lru reuse_evict --predictors tool-nfhc oracle \
  --gpu-blocks 3800 --cpu-blocks 6000 --cost-json costs/costs_a100.json \
  --contend-sec --gpu-admission
