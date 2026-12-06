#!/usr/bin/env bash
# Play back a recorded live run of the policy (results/live/demo12: 12 agent
# sessions on an L40S, replayed until a 15-minute deadline; activity ends
# after about 6 minutes). CPU only, about 20 s.
#
# Each line is one event, with the run's clock on the left:
#   "S03 waiting on the user → predicted back in 6 min (actual 5 min)"
#       the hint the agent client sent after a response
#   "CPU memory full → move N MiB out to disk"
#       which session our policy evicted, and which one LRU would have evicted
#   "S04 back after 31 s → first token in 0.24 s"
#       a resume, marked if our policy had evicted part of that session
# "late" means a session is past its predicted return.
#
# The CPU tier is under heavy pressure here, so our policy eventually evicts
# every session LRU would have evicted too. The run shows the mechanism
# (hints, and evictions where the two policies disagree), not a benefit.
#
# SPEED sets the playback rate (0 prints everything at once). Add --all to
# also show short waits and evictions where both policies agree.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. "${PY:-.venv/bin/python}" -m kvplace.demo view \
  results/live/demo12/tier_reuse --speed "${SPEED:-20}" "$@"
