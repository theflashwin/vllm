# ReturnAware: agent-aware KV cache eviction for vLLM's CPU tier

Artifact for the CS 6222 (Fall 2026) project report *When Does Agent-Aware KV
Cache Eviction Help? A Live Study at vLLM's CPU/Disk Boundary* (Group 11:
Datta Kansal, Jason Mo).

Coding agents pause between model calls to run tools or wait for their user,
and while they pause, their KV cache moves from GPU memory to CPU memory and
then to disk. vLLM evicts by recency at every level. This repository contains
**ReturnAware**, an eviction policy for vLLM's CPU offload tier that evicts the
session predicted to return last, using a hint the agent client sends after
each response. It also contains the trace replay client, a disk tier that can
be slowed down to emulate network storage, a trace-driven simulator, every
recorded live run behind the report, and the scripts that turn those runs
into the report's tables and figures.

The policy plugs into an unmodified vLLM 0.31.0 through the
`OffloadingConnector`'s `cache_policy_module_path`. Nothing in vLLM is
patched. It is tested only with vLLM 0.31.0, since it builds on internals of
vLLM's `LRUCachePolicy`.

## Glossary

| Term | Meaning |
|---|---|
| ReturnAware, `reuse` | Our policy. Live configurations call it `tier_reuse` or `cpu_reuse`, the simulator `reuse_evict`, the code `ReuseAwareCachePolicy`, and the report's tables "Ours". In the simulator, plain `reuse` is a different, prefetching variant the report does not use |
| LRU | vLLM's default eviction policy, the baseline |
| Oracle | ReturnAware given each session's true return time from the trace |
| `tool-nfhc` | Our predictor: the median recent duration of the tool the agent just called, with waits on the user predicted at the 90th percentile, and sessions that end in a context compaction flagged as finished |
| `tool-nfh2` | The same, except that at a compaction it predicts the next tool instead of flagging the session finished |
| `tier_*`, `cpu_*` | Live configurations with a CPU tier plus a disk tier, or a CPU tier only (evicted KV is recomputed) |
| Resume TTFT | Time from a returning session's request to its first output token |
| TBT | Time between output tokens of a streaming response |
| `TIME_SCALE` | Multiplies the trace's arrival times and tool waits. Larger values mean lighter load |
| live35, live70 | Replay traces of 35 and 70 TraceLab sessions (`traces/live/`) |
| TraceLab | A public dataset of Claude Code and Codex sessions with tool timings, from which the traces are built |
| PACE-ICE | Georgia Tech's teaching GPU cluster, where every live run was made |

## Repository layout

| Path | Contents |
|---|---|
| `kvplace/vllm_policy.py` | The ReturnAware `CachePolicy`: per-session lazy heaps and a UDP socket for hints |
| `kvplace/hints.py` | Hint format and UDP transport |
| `kvplace/predictors.py` | Return-time predictors (`tool-nfhc`, `tool-nfh2`, `oracle`, ...) |
| `kvplace/slow_disk.py` | `SlowFileSystemTier`: vLLM's disk tier limited to a set bandwidth |
| `kvplace/replay.py` | Replays a trace against a live vLLM server and records every request |
| `kvplace/trace.py`, `kvplace/tracelab.py` | The trace format and the TraceLab converter |
| `kvplace/sim.py`, `kvplace/baselines.py` | Trace-driven simulator of the three tiers, used to choose live settings |
| `kvplace/demo.py` | Builds the demo trace and plays back a demo run |
| `scripts/run_baselines.sh` | Starts vLLM with each configuration and runs the replay |
| `scripts/pace_live.sbatch` | Slurm wrapper used for every live run |
| `scripts/modal/` | Modal launchers used for the earlier A100 runs and cost measurements |
| `analysis/paper_tables.py` | Every table and figure in the report's evaluation, from `results/live/` |
| `analysis/wait_ccdf.py` | Figure 1 and the trace statistics in the report's introduction |
| `analysis/live_table.py` | One row of metrics for each recorded run |
| `traces/live/`, `traces/tl70/` | The replayed traces (live35, live70, long contexts, demo) |
| `traces/fx/` | 300-session samples for the simulator |
| `results/live/` | Every live run in the report, raw (see below) |
| `costs/` | Measured transfer and compute costs for the simulator (Qwen2.5-7B) |
| `paper/tables/`, `paper/figures/` | The generated tables and figures used in the report |
| `examples/` | Ready-to-run examples, below |
| `tests/` | Unit tests |
| `docs/` | Notes from the project: simulator findings, the GPU admission model, the literature review |

The report's LaTeX source is submitted separately.

Some modules record directions we explored and dropped, and the report does
not use them: `prefetch_experiment.py`, `tier_sweep.py`, `gate_sweep.py`,
`multiseed.py`, `headroom.py`, `evalproto.py`, `gen_synthetic.py`,
`stats.py`, `catraces.py`, `instrument.py`, `microbench.py` and
`decode_scan.py`. The simulator still contains options from those studies
(context limits, swapping, TTLs, chain scheduling). `docs/` explains them.

## Requirements

- **Tables, figures, simulator and most tests:** any machine with Python 3.12
  and [uv](https://docs.astral.sh/uv/). No GPU.
- **Live runs and the policy's tests:** Linux with vLLM 0.31.0. Live runs also
  need one NVIDIA GPU with 48 GB (we used an L40S), 64 GB of host memory, a
  local disk that supports `O_DIRECT` for the disk tier, and access to the
  gated `meta-llama/Llama-3.1-8B-Instruct` weights on Hugging Face.

## Setup

```bash
git clone <this repository> kvplace && cd kvplace
uv venv --python 3.12
uv pip install -r requirements-analysis.txt   # any OS
uv pip install -r requirements-live.txt       # Linux with a GPU: adds vLLM 0.31.0
```

For live runs, also log in to Hugging Face once, and keep the model weights
out of a small home directory quota:

```bash
.venv/bin/hf auth login
export HF_HOME=<scratch>/hf
```

## Examples

All examples run from the repository root.

| Example | What it shows | Needs | Time |
|---|---|---|---|
| `examples/01_tests.sh` | Unit tests, including the policy driven through vLLM's real `CPUOffloadingManager` | vLLM (Linux). Without it, see the script for the subset to run | 15 s |
| `examples/02_paper_results.sh` | Regenerates every table and figure in the report's evaluation from the recorded runs | uv | 15 s |
| `examples/03_simulator.sh` | LRU against ReturnAware in the simulator. The script explains its output | uv | 10 s |
| `examples/04_live_demo.sh` | A live vLLM run of ReturnAware, then a playback of each hint, each eviction (with LRU's choice next to it) and each resume | GPU | 20 min |
| `examples/05_paper_runs.sh` | Submits every live run in the report as Slurm jobs | Slurm, GPUs | 58 jobs of 1 to 3.5 h |
| `examples/06_demo_playback.sh` | Plays back the recorded demo run from example 04 | uv | 1 min |

## Reproducing the report's results

### From the recorded runs (no GPU)

`examples/02_paper_results.sh` rewrites `paper/tables/` and `paper/figures/`
from `results/live/`, then prints one row of metrics per live70 run:

| Report | Output |
|---|---|
| Resume TTFT table | `paper/tables/ttft.tex` |
| TTFT by percentile | `paper/figures/ttft_percentiles.pdf` |
| TTFT breakdown | `paper/figures/ttft_breakdown.pdf` |
| Disk reads and recomputation table | `paper/tables/work.tex` |
| Savings figure | `paper/figures/savings.pdf` |
| Resumes that recompute table | `paper/tables/recompute_resumes.tex` |
| Time between tokens | `paper/figures/tbt_cdf.pdf` |
| CPU tier size table | `paper/tables/live35.tex` |

**Check:** the outputs are deterministic (bootstrap intervals use a fixed
seed), so after the script runs, `git status --short paper` should print
nothing. Any change means the results differ from the report's.
`paper/tables/summary.json` holds every metric for each run, for the numbers
quoted in the text.

The report's A100 numbers (§7.3) come from `results/live/paired100_*`:

```bash
uv run -q --no-project --python 3.12 --with numpy \
  python analysis/live_table.py results/live/paired100_a_a100 results/live/paired100_b_a100 results/live/paired100_a2_a100
```

### Figure 1 and the trace statistics

These come from the public TraceLab dataset (100 MB), which is too large to
include:

```bash
curl -L -o traces/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
PYTHONPATH=. .venv/bin/python -m kvplace.tracelab traces/syfi_coding_trace.jsonl.gz \
  -o traces/tracelab_claude.jsonl --provider claude --max-context 200000
uv run -q --no-project --python 3.12 --with numpy --with matplotlib \
  python analysis/wait_ccdf.py traces/tracelab_claude.jsonl
```

Expected output: 5,543 sessions, waits of 0.12 s at the median, 52 s at p90
and 1,233 s at p99, and a median context of 72k tokens, and
`paper/figures/wait_ccdf.pdf` unchanged.

### From scratch (GPU days)

`examples/05_paper_runs.sh` submits every live configuration with the
settings we used. Each run writes `results/live/<trace>_<jobid>/` with
`args.json` (settings), `node.txt` (host, GPU and disk check), and for each
policy `requests.csv` (every request with its TTFT and end-to-end time),
`metrics_delta.json` (vLLM's Prometheus counters over the run), `server.log`
and `summary.txt`. To rebuild the tables from new runs, point the run lists
at the top of `analysis/paper_tables.py` at the new directories. Expect the
tail to vary between runs: in the 21 GB slow-disk setting, two LRU runs gave
p90 resume TTFTs of 4.0 and 4.2 s.

A single configuration, for example LRU with a 12.6 GB CPU tier and a disk
throttled to 0.25 GB/s:

```bash
TRACE=traces/live/live70_ts0.35.jsonl CONFIGS=tier_lru PREDICTOR=tool-nfh2 \
  CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=2.0 DEADLINE_S=14400 \
  sbatch --gres=gpu:l40s:1 --mem=64G -t 4:30:00 scripts/pace_live.sbatch
```

The sbatch header uses PACE's `ice-gpu` partition. On another cluster, pass
`--partition`. Without Slurm, run `scripts/run_baselines.sh` with the same
variables, as `examples/04_live_demo.sh` does: its defaults match the live
runs (Llama 3.1 8B, 3,800 GPU blocks, UDP hints). `PREDICTOR` sets the hints
every configuration receives, LRU included, so all of them see the same
request traffic.

## The recorded runs

`results/live/` holds the raw output of every run in the report:

| Runs | What they are |
|---|---|
| `live70_ts0.35_*` | live70 at 12.6 and 21 GB CPU tiers, with a disk throttled to 0.25 GB/s and without a disk |
| `tl70_longctx_*` | The long-context trace, 21 GB CPU tier, native disk |
| `live35_*` | CPU tier size and disk speed: 4.2 or 32 GB, native disk or 0.5 or 0.25 GB/s, three runs per policy. Our policy used `tool-nfh2` here |
| `demo12` | The demo run from `examples/04_live_demo.sh` (L40S, 15 minutes), with the policy's and the client's event logs. Under this much pressure, our policy eventually evicts every session LRU would have evicted too, so the playback shows the mechanism rather than a benefit |
| `paired100_*` | Earlier A100 runs with Qwen2.5-7B on Modal, at an overloaded setting. `paired100_a`'s `tier_reuse` ran the first version of the policy, which scored every chunk on each eviction and stalled the scheduler (p50 232 s); `paired100_a2` repeats it with the per-session index |

Details a reader of the raw runs should know:

- In the 21 GB slow-disk setting, `7131811`, `7131812` and `7131813` share one
  device for disk reads and writes (`disk_shared` in `args.json`), and the
  other runs (`7124915`, `7131807`, `7131808`) do not. The report pools them.
- `7124913` (LRU, 12.6 GB) and the 21 GB runs numbered `7124*` ran at an
  earlier commit than the `7131*` runs (`node.txt` records each commit). The
  changes in between added the shared-disk option and the `tool-nfhc`
  predictor, and do not affect LRU.
- `7124171` and `7124172` are LRU at a 4.2 GB CPU tier and time scales 1.0 and
  2.0: the load check that chose time scale 2.0 (p90 resume TTFT 55 s at 1.0,
  2.7 s at 2.0). `7124914` and `7124916` are our policy with `tool-nfh2`.
- The `args.json` files record trace paths as `research/traces/...`, and the
  A100 runs' trace is not included: the runs were made when this code lived
  in a `research/` directory of a vLLM fork. This repository's history is
  that directory's history.

## The traces

`traces/live/live35.jsonl`, `traces/live/live70_ts0.35.jsonl` and
`traces/tl70/tl70_longctx.jsonl` are the exact inputs of the live runs. Each
line is one session: its start time and, for each model call, the new input
tokens, output tokens, and the tool called afterwards with its duration. They
were converted from TraceLab with `kvplace.tracelab`, which samples sessions,
scales token counts (`--token-scale`, the `ts0.35` in live70's name) and caps
contexts and waits. The long-context trace was built with

```bash
PYTHONPATH=. .venv/bin/python -m kvplace.tracelab traces/syfi_coding_trace.jsonl.gz \
  --provider claude --rebase-rate 0.02 --sessions 70 --seed 1 \
  --token-scale 0.3 --max-context 64000 --max-gap-s 600 -o traces/tl70/tl70_longctx.jsonl
```

The exact options for live35 and live70 were not recorded, so the committed
files are the reference. `traces/live/demo12.jsonl` is built from live70 by
`kvplace.demo trace` (see `examples/04_live_demo.sh`).

## How the policy is loaded

`scripts/run_baselines.sh` starts `vllm serve` with this
`--kv-transfer-config` for `tier_reuse`:

```json
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_connector_extra_config": {
   "block_size": 16, "cpu_bytes_to_use": 12582912000,
   "eviction_policy": "ReuseAwareCachePolicy",
   "cache_policy_module_path": "kvplace.vllm_policy",
   "spec_name": "TieringOffloadingSpec",
   "secondary_tiers": [{"type": "SlowFileSystemTier", "module_path": "kvplace.slow_disk",
                        "gb_per_s": 0.25, "root_dir": "/tmp/kvplace_fs"}]}}
```

It also puts this repository on `PYTHONPATH` and sets
`KVPLACE_HINT_ADDR=127.0.0.1:<port>`, the address where the policy listens
for hints.

## License

Apache License 2.0. See `LICENSE`.
