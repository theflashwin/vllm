#!/usr/bin/env bash
# Run the four live jobs behind the report's main claims, then check them with
# repro/check_claims.py. Every run uses the live70 trace and a 12.6 GB CPU tier,
# with the settings of the report's runs:
#
#   tier_lru, tier_reuse   LRU and our policy, disk tier throttled to 0.25 GB/s
#   cpu_lru, cpu_reuse     LRU and our policy, no disk tier (evicted KV is
#                          recomputed)
#
# Each job takes about 3.5 hours on an L40S (3 minutes of vLLM start-up, then
# a replay cut off at 4 hours). With Slurm the four run in parallel: about 4
# hours of wall time, 14 GPU-hours. Without Slurm they run one after another
# on this machine: about 14 hours.
#
# Usage, from the repository root (after the README's GPU setup):
#   bash repro/run_claims.sh            # submit four Slurm jobs
#   bash repro/run_claims.sh --local    # run here, one after another
# Then, when all four have finished:
#   .venv/bin/python repro/check_claims.py results/live/claims_<stamp>
#
# Every invocation writes to new directories results/live/claims_<stamp>_*, so
# running it twice never overwrites earlier results. On a cluster other than
# PACE, set PARTITION (and GRES if the GPU type is named differently).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=slurm
case ${1:-} in
  "") ;;
  --local) MODE=local ;;
  -h | --help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option $1 (use --local or --help)" >&2; exit 2 ;;
esac

[[ -x .venv/bin/vllm ]] || {
  echo "no .venv/bin/vllm: install requirements-gpu.txt first (see README)" >&2
  exit 1
}
if [[ $MODE == slurm ]] && ! command -v sbatch >/dev/null; then
  echo "sbatch not found: run with --local on a GPU machine without Slurm" >&2
  exit 1
fi

PREFIX=results/live/claims_$(date +%Y%m%d_%H%M%S)
COMMON=(TRACE=traces/live/live70_ts0.35.jsonl CPU_BYTES=12582912000 TIME_SCALE=2.0
  DEADLINE_S=14400)
# LRU ignores hints; its runs in the report recorded tool-nfh2.
JOBS=(
  "tier_lru PREDICTOR=tool-nfh2 DISK_GB_S=0.25"
  "tier_reuse PREDICTOR=tool-nfhc DISK_GB_S=0.25"
  "cpu_lru PREDICTOR=tool-nfh2"
  "cpu_reuse PREDICTOR=tool-nfhc"
)

for job in "${JOBS[@]}"; do
  read -r cfg vars <<<"$job"
  run=${PREFIX#results/live/}_$cfg
  # shellcheck disable=SC2086
  if [[ $MODE == slurm ]]; then
    env "${COMMON[@]}" $vars CONFIGS=$cfg RUN=$run \
      sbatch -J "claims-$cfg" --gres="${GRES:-gpu:l40s:1}" --mem=64G -t 4:30:00 \
      ${PARTITION:+--partition=$PARTITION} scripts/pace_live.sbatch
  else
    env "${COMMON[@]}" $vars CONFIGS=$cfg RUN=$run OUT=results/live/$run \
      FS_DIR="${FS_DIR:-$PWD/kvplace_fs}" scripts/run_baselines.sh
  fi
done

echo
echo "Runs go to ${PREFIX}_{tier_lru,tier_reuse,cpu_lru,cpu_reuse}."
[[ $MODE == slurm ]] && echo "Watch them with: squeue -u \$USER"
echo "When all four have finished: .venv/bin/python repro/check_claims.py $PREFIX"
