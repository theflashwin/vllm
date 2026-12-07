#!/usr/bin/env bash
# Start vLLM with each configuration in CONFIGS, replay a trace against it,
# and collect results in $OUT/<config>/: requests.csv, metrics_delta.json,
# server.log and summary.txt. Defaults match the paper's live runs; on Slurm,
# scripts/pace_live.sbatch wraps this script.
#
# Usage, from the repository root on a GPU machine:
#   TRACE=traces/live/live35.jsonl scripts/run_baselines.sh
#   TRACE=... CONFIGS="cpu_lru cpu_reuse" CPU_BYTES=12582912000 scripts/run_baselines.sh
#
# Configurations: tier_* use a CPU tier plus a disk tier, cpu_* a CPU tier
# only (evicted KV is recomputed), gpu_only no offloading. *_lru and *_arc are
# vLLM's policies, *_reuse is ReturnAware (kvplace.vllm_policy).
set -euo pipefail

MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
TRACE=${TRACE:?set TRACE to a trace JSONL}
FS_DIR=${FS_DIR:-${TMPDIR:-/tmp}/kvplace_fs}   # needs up to 300 GB per run
[[ $FS_DIR == /* ]] || FS_DIR=$PWD/$FS_DIR  # the server runs in another directory
PORT=${PORT:-8000}
GPU_BLOCKS=${GPU_BLOCKS:-3800}          # limits the GPU KV cache (16 tokens per block)
CPU_BYTES=${CPU_BYTES:-12582912000}     # CPU tier size in bytes
BLOCK_SIZE=${BLOCK_SIZE:-16}
MAX_LEN=${MAX_LEN:-32768}
TIME_SCALE=${TIME_SCALE:-1.0}
PREDICTOR=${PREDICTOR:-tool-nfhc}       # hints every config receives (kvplace.predictors)
CONFIGS=${CONFIGS:-"tier_lru tier_reuse"}
RUN=${RUN:-$(date +%Y%m%d_%H%M%S)}
OUT=${OUT:-results/live/$RUN}
PY=${PY:-.venv/bin/python}
VLLM=${VLLM:-.venv/bin/vllm}
HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-600}
DEADLINE_S=${DEADLINE_S:-}              # stop the replay and save rows after this
DISK_GB_S=${DISK_GB_S:-}                # emulate a disk this slow (GB/s); unset: real speed
DISK_SHARED=${DISK_SHARED:-}            # set: reads and writes share the DISK_GB_S device
DEMO=${DEMO:-}                          # set: log hints, evictions and turns for kvplace.demo
# UDP port where the policy listens for hints. Empty: send each hint as an
# extra one-token request through the engine instead (the early design).
HINT_PORT=${HINT_PORT-8001}
# FlashInfer's sampler compiles at start-up; replays decode greedily anyway.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
HINT_TRANSPORT=request
if [[ -n $HINT_PORT ]]; then
  HINT_TRANSPORT=udp
  export KVPLACE_HINT_ADDR=127.0.0.1:$HINT_PORT
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

kv_config() {
  local policy=$1 tiers=$2
  local extra="\"block_size\": $BLOCK_SIZE, \"cpu_bytes_to_use\": $CPU_BYTES"
  case $policy in
    lru|arc) extra+=", \"eviction_policy\": \"$policy\"" ;;
    reuse) extra+=", \"eviction_policy\": \"ReuseAwareCachePolicy\""
           extra+=", \"cache_policy_module_path\": \"kvplace.vllm_policy\"" ;;
  esac
  if [[ $tiers == tier ]]; then
    local tier="\"type\": \"fs\""
    if [[ -n $DISK_GB_S ]]; then
      tier="\"type\": \"SlowFileSystemTier\", \"module_path\": \"kvplace.slow_disk\""
      tier+=", \"gb_per_s\": $DISK_GB_S"
      if [[ -n $DISK_SHARED ]]; then tier+=", \"shared\": true"; fi
    fi
    extra+=", \"spec_name\": \"TieringOffloadingSpec\""
    extra+=", \"secondary_tiers\": [{$tier, \"root_dir\": \"$FS_DIR\"}]"
  fi
  echo "{\"kv_connector\": \"OffloadingConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {$extra}}"
}

# Sets EXTRA_ARGS for a config name.
set_args() {
  EXTRA_ARGS=()
  case $1 in
    gpu_only) return ;;
    cpu_lru)    EXTRA_ARGS=(--kv-transfer-config "$(kv_config lru cpu)") ;;
    cpu_arc)    EXTRA_ARGS=(--kv-transfer-config "$(kv_config arc cpu)") ;;
    cpu_reuse)  EXTRA_ARGS=(--kv-transfer-config "$(kv_config reuse cpu)") ;;
    tier_lru)   EXTRA_ARGS=(--kv-transfer-config "$(kv_config lru tier)") ;;
    tier_arc)   EXTRA_ARGS=(--kv-transfer-config "$(kv_config arc tier)") ;;
    tier_reuse) EXTRA_ARGS=(--kv-transfer-config "$(kv_config reuse tier)") ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}

wait_healthy() {
  for _ in $(seq "$HEALTH_TIMEOUT_S"); do
    curl -sf "localhost:$PORT/health" >/dev/null && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died" >&2; return 1; }
    sleep 1
  done
  echo "server not healthy after $HEALTH_TIMEOUT_S s" >&2
  return 1
}

# FS_DIR is wiped between configs; refuse anything that doesn't look scratch.
[[ $FS_DIR == *kvplace* ]] || { echo "FS_DIR must contain 'kvplace'" >&2; exit 1; }
# A RAM-backed FS_DIR would make disk reads as fast as memory.
mkdir -p "$FS_DIR"
case $(stat -f -c %T "$FS_DIR" 2>/dev/null) in
  tmpfs | ramfs) echo "FS_DIR $FS_DIR is in RAM; set FS_DIR to a local disk" >&2; exit 1 ;;
esac

mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || echo unknown > "$OUT/commit.txt"
cp "$TRACE" "$OUT/trace.jsonl"
# shellcheck disable=SC2086
configs_json=$(printf '"%s", ' $CONFIGS)
cat > "$OUT/args.json" <<EOF
{
 "model": "$MODEL",
 "trace": "$TRACE",
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)",
 "configs": [${configs_json%, }],
 "predictor": "$PREDICTOR",
 "time_scale": $TIME_SCALE,
 "gpu_blocks": $GPU_BLOCKS,
 "cpu_bytes": $CPU_BYTES,
 "max_len": $MAX_LEN,
 "block_size": $BLOCK_SIZE,
 "deadline_s": ${DEADLINE_S:-0},
 "disk_gb_s": ${DISK_GB_S:-null},
 "disk_shared": $([[ -n $DISK_SHARED ]] && echo true || echo false),
 "hint_transport": "$HINT_TRANSPORT"
}
EOF

for cfg in $CONFIGS; do
  echo "=== $cfg ==="
  dir=$OUT/$cfg
  mkdir -p "$dir"
  rm -rf "$FS_DIR" && mkdir -p "$FS_DIR"
  set_args "$cfg"
  events=()
  if [[ -n $DEMO ]]; then
    rm -f "$dir/policy_events.jsonl" "$dir/client_events.jsonl"
    export KVPLACE_DEMO_LOG=$PWD/$dir/policy_events.jsonl
    events=(--events "$dir/client_events.jsonl")
  fi
  # Serve from the arm's directory: vLLM runs `python -m vllm...` subprocesses,
  # and the arm's directory keeps their working files with its results.
  (cd "$dir" && exec "$VLLM" serve "$MODEL" --port "$PORT" \
    --block-size "$BLOCK_SIZE" --max-model-len "$MAX_LEN" \
    --num-gpu-blocks-override "$GPU_BLOCKS" \
    --enable-prompt-tokens-details \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}) > "$dir/server.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  wait_healthy
  # A buffered fs tier serves disk reads from the page cache.
  if grep -q "O_DIRECT is not supported" "$dir/server.log"; then
    echo "$cfg: fs tier fell back to buffered I/O; move FS_DIR" >&2
    exit 1
  fi
  $PY -m kvplace.replay "$TRACE" --url "http://localhost:$PORT" \
    --predictor "$PREDICTOR" --time-scale "$TIME_SCALE" --out "$dir" \
    --block-size "$BLOCK_SIZE" ${DEADLINE_S:+--deadline-s "$DEADLINE_S"} \
    ${HINT_PORT:+--hint-addr "127.0.0.1:$HINT_PORT"} ${events[@]+"${events[@]}"} \
    | tee "$dir/summary.txt"
  if [[ -n $HINT_PORT && $cfg == *reuse && ${KVPLACE_LOG_HINTS:-} == 1 ]]; then
    sent=$(grep -c '^hint_udp,' "$dir/requests.csv" || true)
    got=$(grep -c 'kvplace hint .*(udp)' "$dir/server.log" || true)
    # The policy reads datagrams on its next call, so the last few can be unread.
    echo "UDP hints: $sent sent, $got read by the policy" | tee -a "$dir/summary.txt"
    if ((sent > 0 && got == 0)); then
      echo "$cfg: the policy read no UDP hints" >&2
      exit 1
    fi
  fi
  kill "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null || true
done
echo "results in $OUT"
