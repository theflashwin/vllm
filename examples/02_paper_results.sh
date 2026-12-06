#!/usr/bin/env bash
# Regenerate the paper's tables (paper/tables/*.tex) and figures
# (paper/figures/*.pdf) from the recorded live runs in results/live/.
# No GPU, about 15 s. Needs uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run -q --no-project --python 3.12 --with numpy --with matplotlib \
  python analysis/paper_tables.py
# Per-run numbers (TTFT, TBT, disk reads, recomputation, queueing) for every
# arm, with bootstrap intervals, as a tab-separated table:
uv run -q --no-project --python 3.12 --with numpy \
  python analysis/live_table.py results/live/live70_ts0.35_* results/live/tl70_longctx_*
