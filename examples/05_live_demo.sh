#!/usr/bin/env bash
# A short live run of our policy in vLLM, then a readable playback of what it
# did: the hint the agent client sends after each response, every eviction
# with the session LRU would have evicted instead, and each resume.
#
# Needs a Linux machine with one NVIDIA GPU (48 GB, we used an L40S), 64 GB of
# host memory, a local disk for the disk tier, and access to the gated
# meta-llama/Llama-3.1-8B-Instruct weights (about 16 GB, downloaded on first
# use). About 20 minutes: vLLM starts in about 3, the replay stops at 15.
# The run goes to a new results/live/demo12_<time>, so the recorded demo12
# that examples/03_demo_playback.sh plays is left alone.
#
# On a Slurm cluster, submit the same run with scripts/pace_live.sbatch:
#   TRACE=traces/live/demo12.jsonl CONFIGS=tier_reuse PREDICTOR=tool-nfhc \
#   CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=1.0 DEADLINE_S=900 DEMO=1 \
#   RUN=demo12_new sbatch --gres=gpu:l40s:1 --mem=64G -t 0:45:00 scripts/pace_live.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
RUN=demo12_$(date +%Y%m%d_%H%M%S)

# traces/live/demo12.jsonl: the first 12 sessions of live70 with their start
# times compressed, so the CPU tier fills within minutes. Rebuild it with:
#   PYTHONPATH=. $PY -m kvplace.demo trace traces/live/live70_ts0.35.jsonl \
#     traces/live/demo12.jsonl --sessions 12 --start-scale 0.15
TRACE=traces/live/demo12.jsonl CONFIGS=tier_reuse PREDICTOR=tool-nfhc \
  MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_BLOCKS=3800 \
  CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=1.0 DEADLINE_S=900 \
  HINT_PORT=${HINT_PORT:-8001} KVPLACE_LOG_HINTS=1 DEMO=1 \
  FS_DIR=${FS_DIR:-$PWD/kvplace_fs} RUN=$RUN OUT=results/live/$RUN \
  scripts/run_baselines.sh

# Playback at 8x real time. --speed 0 prints everything at once.
PYTHONPATH=. "$PY" -m kvplace.demo view "results/live/$RUN/tier_reuse" --speed 8
