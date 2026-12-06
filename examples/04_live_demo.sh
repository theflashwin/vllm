#!/usr/bin/env bash
# A short live run of our policy in vLLM, then a readable playback of what it
# did: the hint the agent client sends after each response, every eviction
# with the session LRU would have evicted instead, and each resume.
#
# Needs a Linux machine with one NVIDIA GPU (48 GB; we used an L40S), 32 GB of
# free host memory, a local disk for the disk tier, and access to the gated
# meta-llama/Llama-3.1-8B-Instruct weights. About 20 minutes.
#
# On a Slurm cluster, submit the same run with scripts/pace_live.sbatch:
#   TRACE=traces/live/demo12.jsonl CONFIGS=tier_reuse PREDICTOR=tool-nfhc \
#   CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=1.0 DEADLINE_S=900 DEMO=1 \
#   RUN=demo12 sbatch --gres=gpu:l40s:1 --mem=64G -t 0:45:00 scripts/pace_live.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

# traces/live/demo12.jsonl: the first 12 sessions of live70 with their start
# times compressed, so the CPU tier fills within minutes. Rebuild it with:
#   PYTHONPATH=. $PY -m kvplace.demo trace traces/live/live70_ts0.35.jsonl \
#     traces/live/demo12.jsonl --sessions 12 --start-scale 0.15
TRACE=traces/live/demo12.jsonl CONFIGS=tier_reuse PREDICTOR=tool-nfhc \
  MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_BLOCKS=3800 \
  CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=1.0 DEADLINE_S=900 \
  HINT_PORT=${HINT_PORT:-8001} KVPLACE_LOG_HINTS=1 DEMO=1 \
  FS_DIR=${FS_DIR:-/tmp/kvplace_fs_demo} RUN=demo12 OUT=results/live/demo12 \
  scripts/run_baselines.sh

# Playback at 8x real time; --speed 0 prints everything at once.
PYTHONPATH=. "$PY" -m kvplace.demo view results/live/demo12/tier_reuse --speed 8
