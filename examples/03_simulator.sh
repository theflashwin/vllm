#!/usr/bin/env bash
# LRU against our eviction policy (reuse_evict) in the trace-driven simulator,
# on the live70 trace with the live runs' GPU cache size (3,800 blocks) and
# GPU admission modeled. CPU only, about 10 s.
#
# Output: one row per policy and predictor. resume_ttft_p50/p90/p99 are resume
# TTFT percentiles in seconds; resume_frac_gpu/cpu/sec/lost are the shares of
# resumed tokens served from the GPU, the CPU tier, disk, or recomputed. With
# true return times (oracle), reuse_evict serves more resumes from the CPU tier
# and fewer from disk than LRU, and has a lower p90. With the coarser tool
# predictor it does slightly worse than LRU here: the simulator only guided
# which settings to run live.
#
# The cost model (costs/costs_a100.json) was measured for Qwen2.5-7B on an
# A100, not Llama 3.1 8B on an L40S, so the numbers illustrate the mechanism
# and do not reproduce the paper's live results. The simulator also sends each
# hint as an extra request, which is why LRU's rows differ by predictor.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. uv run -q --no-project --python 3.12 python -m kvplace.sim \
  traces/live/live70_ts0.35.jsonl \
  --policies lru reuse_evict --predictors tool-nfhc oracle \
  --gpu-blocks 3800 --cpu-blocks 6000 --cost-json costs/costs_a100.json \
  --contend-sec --gpu-admission
