#!/usr/bin/env bash
# Every live run behind the paper's tables, as Slurm jobs (one GPU each).
# Results land in results/live/<run>_<jobid>/. examples/02_reproduce_results.sh
# reads the run directories listed in analysis/paper_tables.py, so point
# L70/L35_RUNS there at the new directories to rebuild the tables from them.
#
# Cost: each live70 or long-context job takes about 3.5 hours on an L40S,
# each live35 job about 1 hour. 15 + 4 + 3 + 36 = 58 jobs in total.
set -euo pipefail
cd "$(dirname "$0")/.."
SB="sbatch --gres=gpu:l40s:1 --mem=64G"
L70=traces/live/live70_ts0.35.jsonl
ARMS="tier_lru:tool-nfh2 tier_reuse:tool-nfhc tier_reuse:oracle"

# Tables 2-4 and Figures 2-5: live70 with a slow disk and without a disk, at
# two CPU tier sizes (12.6 and 21 GB). The 21 GB slow-disk setting was run
# twice per policy.
for cpu in 12582912000 20971520000; do
  for arm in $ARMS; do
    cfg=${arm%%:*}
    TRACE=$L70 CONFIGS=$cfg PREDICTOR=${arm#*:} CPU_BYTES=$cpu DISK_GB_S=0.25 \
      TIME_SCALE=2.0 DEADLINE_S=14400 $SB -t 4:30:00 scripts/pace_live.sbatch
    TRACE=$L70 CONFIGS=${cfg/tier/cpu} PREDICTOR=${arm#*:} CPU_BYTES=$cpu \
      TIME_SCALE=2.0 DEADLINE_S=14400 $SB -t 4:30:00 scripts/pace_live.sbatch
  done
done
# The second 21 GB slow-disk set shares one device for disk reads and writes
# (DISK_SHARED=1), so write-through traffic delays reads.
for arm in $ARMS; do
  TRACE=$L70 CONFIGS=${arm%%:*} PREDICTOR=${arm#*:} CPU_BYTES=20971520000 \
    DISK_GB_S=0.25 DISK_SHARED=1 TIME_SCALE=2.0 DEADLINE_S=14400 $SB -t 4:30:00 \
    scripts/pace_live.sbatch
done

# Supporting runs: the load check that chose time scale 2.0 (LRU, 4.2 GB CPU
# tier, native disk, time scale 1.0 and 2.0), and our policy with the
# end-aware tool-nfh2 predictor at 12.6 and 21 GB.
for ts in 1.0 2.0; do
  TRACE=$L70 CONFIGS=tier_lru PREDICTOR=tool-nfh2 CPU_BYTES=4194000000 \
    TIME_SCALE=$ts DEADLINE_S=14400 $SB -t 4:30:00 scripts/pace_live.sbatch
done
for cpu in 12582912000 20971520000; do
  TRACE=$L70 CONFIGS=tier_reuse PREDICTOR=tool-nfh2 CPU_BYTES=$cpu DISK_GB_S=0.25 \
    TIME_SCALE=2.0 DEADLINE_S=14400 $SB -t 4:30:00 scripts/pace_live.sbatch
done

# Long contexts (64k cap, twice the GPU blocks), 21 GB CPU tier, native disk.
for arm in $ARMS; do
  TRACE=traces/tl70/tl70_longctx.jsonl CONFIGS=${arm%%:*} PREDICTOR=${arm#*:} \
    CPU_BYTES=20971520000 GPU_BLOCKS=7600 MAX_LEN=65536 TIME_SCALE=2.0 \
    DEADLINE_S=14400 $SB -t 4:45:00 scripts/pace_live.sbatch
done

# Table 5 (CPU tier size): live35, three runs per arm, CPU tier 4.2 or 32 GB,
# native disk or throttled to 0.5 or 0.25 GB/s. These runs used the
# tool-nfh2 predictor for our policy.
for rep in 1 2 3; do
  for cpu in 4194000000 32000000000; do
    for disk in "" 0.5 0.25; do
      for cfg in tier_lru tier_reuse; do
        TRACE=traces/live/live35.jsonl CONFIGS=$cfg PREDICTOR=tool-nfh2 \
          CPU_BYTES=$cpu DISK_GB_S=$disk TIME_SCALE=0.5 DEADLINE_S=3600 \
          $SB -t 1:30:00 scripts/pace_live.sbatch
      done
    done
  done
done
