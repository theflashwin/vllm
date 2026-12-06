#!/usr/bin/env bash
# Play back the recorded demo run (results/live/demo12, made with
# examples/04_live_demo.sh on an L40S at PACE). No GPU, about 1 minute.
#
# Each line is one event, with the run's clock on the left:
#   "S03 waiting on the user -> predicted back in 6 min (actual 5 min)"
#       the hint the agent client sent after a response
#   "CPU memory full -> move N MiB out to disk"
#       an eviction: which session ours evicted, and which one LRU would have
#       evicted in the same call
#   "S04 back after 31 s -> first token in 0.24 s"
#       a resume, marked when our policy had evicted part of that session
# The summary at the end counts hints, disagreements with LRU, and resumes.
#
# --speed sets the playback rate (0 prints everything at once), --all also
# shows short waits and evictions where both policies agree.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. uv run -q --no-project --python 3.12 python -m kvplace.demo view \
  results/live/demo12/tier_reuse --speed "${SPEED:-20}" "$@"
