#!/usr/bin/env bash
# Play back a recorded live run of the policy (results/live/demo12: 12 agent
# sessions for 15 minutes on an L40S). CPU only, about 1 minute.
#
# Each line is one event, with the run's clock on the left:
#   "S03 waiting on the user -> predicted back in 6 min (actual 5 min)"
#       the hint the agent client sent after a response
#   "CPU memory full -> move N MiB out to disk"
#       which session our policy evicted, and which one LRU would have evicted
#   "S04 back after 31 s -> first token in 0.24 s"
#       a resume, marked if our policy had evicted part of that session
#
# SPEED sets the playback rate (0 prints everything at once). Add --all to
# also show short waits and evictions where both policies agree.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. "${PY:-.venv/bin/python}" -m kvplace.demo view \
  results/live/demo12/tier_reuse --speed "${SPEED:-20}" "$@"
