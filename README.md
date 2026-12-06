# ReturnAware: agent-aware KV cache eviction for vLLM's CPU tier

Artifact for the CS 6222 (Fall 2026) project report *When Does Agent-Aware KV
Cache Eviction Help? A Live Study at vLLM's CPU/Disk Boundary* (Group 11:
Datta Kansal, Jason Mo).

Coding agents pause between model calls to run tools or wait for their user,
and while they pause, their KV cache moves from GPU memory to CPU memory and
then to disk. vLLM evicts by recency at every level. This repository contains
**ReturnAware**, an eviction policy for vLLM's CPU offload tier that evicts the
session predicted to return last, using a hint the agent client sends after
each response. It also contains the trace replay client, the slow-disk tier
used to emulate network storage, a trace-driven simulator, every recorded live
run behind the paper, and the scripts that turn those runs into the paper's
tables and figures.

The policy plugs into an unmodified `pip install vllm==0.31.0` through the
`OffloadingConnector`'s `cache_policy_module_path`. Nothing in vLLM is patched.

## Repository layout

| Path | Contents | Paper |
|---|---|---|
| `kvplace/vllm_policy.py` | The ReturnAware `CachePolicy`: per-session lazy heaps, UDP hint socket | §4, §5 |
| `kvplace/hints.py` | Hint format and UDP transport | §4, §5 |
| `kvplace/predictors.py` | Return-time predictors: `tool-nfhc` (ours), `tool-nfh2`, `oracle` | §4 |
| `kvplace/slow_disk.py` | `SlowFileSystemTier`: vLLM's disk tier limited to a set bandwidth | §5 |
| `kvplace/replay.py` | Replays a trace against a live vLLM server and records every request | §6 |
| `kvplace/tracelab.py`, `kvplace/trace.py` | TraceLab conversion and the trace format | §6 |
| `kvplace/sim.py` and the sweep modules | Trace-driven simulator of the three tiers, used to choose live settings | §6 |
| `kvplace/demo.py` | Builds the demo trace and plays back a recorded run | Demo |
| `scripts/run_baselines.sh` | Starts vLLM with one configuration and runs the replay | §6 |
| `scripts/pace_live.sbatch` | Slurm wrapper used for every live run on PACE-ICE | §6 |
| `scripts/modal/` | Modal launchers for the earlier A100 runs and cost measurements | §7 |
| `analysis/paper_tables.py` | Every table and figure in §7 from `results/live/` | §7 |
| `analysis/wait_ccdf.py` | Figure 1 and the trace statistics in §1 and §2 | §1, §2 |
| `analysis/live_table.py` | One row of metrics per recorded run | §7 |
| `traces/live/`, `traces/tl70/` | The replayed traces (live35, live70, long contexts, demo) | §6 |
| `traces/fx/` | 300-session samples used by the simulator | §6 |
| `results/live/` | Every live run in the paper, raw (see below) | §7 |
| `results/gate/` | Simulator sweeps that located the regime where eviction order can matter | §6 |
| `costs/` | Measured transfer and compute costs for the simulator | §6 |
| `paper/tables/`, `paper/figures/` | Generated tables and figures, as used in the paper | §7 |
| `examples/` | Ready-to-run examples, below | |
| `tests/` | Unit tests | |
| `docs/` | Notes kept during the project: simulator findings, the GPU admission model, literature review | |

The paper's LaTeX source is submitted separately.

## Requirements

- **Tables, figures, simulator and tests:** any machine with Python 3.12 and
  [uv](https://docs.astral.sh/uv/). No GPU.
- **Live runs:** Linux with one NVIDIA GPU with 48 GB (we used an L40S on
  Georgia Tech's PACE-ICE cluster), 64 GB of host memory, a local disk that
  supports `O_DIRECT` for the disk tier, CUDA drivers for vLLM 0.31.0, and
  access to the gated `meta-llama/Llama-3.1-8B-Instruct` weights on Hugging
  Face.

## Setup

```bash
git clone <this repository> kvplace && cd kvplace
uv venv --python 3.12
uv pip install -r requirements.txt
```

For live runs, also log in to Hugging Face once and keep the model weights
out of a small home directory quota:

```bash
.venv/bin/hf auth login
export HF_HOME=<scratch>/hf
```

## Examples

All examples run from the repository root.

| Example | What it shows | Needs | Time |
|---|---|---|---|
| `examples/01_tests.sh` | Unit tests, including the policy driven through vLLM's real `CPUOffloadingManager` | vLLM installed (CPU is fine) | 15 s |
| `examples/02_paper_results.sh` | Regenerates every table and figure in §7 from the recorded runs | uv | 15 s |
| `examples/03_simulator.sh` | LRU against ReturnAware in the simulator, with the tool predictor and the oracle | uv | 10 s |
| `examples/04_live_demo.sh` | A live vLLM run of ReturnAware, then a playback of each hint, each eviction (with LRU's choice next to it) and each resume | GPU | 20 min |
| `examples/05_paper_runs.sh` | Submits every live run in the paper as Slurm jobs | Slurm, GPUs | 54 jobs of 1 to 3.5 h |

## Reproducing the paper's results

**From the recorded runs (no GPU).** `examples/02_paper_results.sh` rewrites
`paper/tables/*.tex` and `paper/figures/*.pdf` from `results/live/`:

| Paper | Output |
|---|---|
| Resume TTFT table | `paper/tables/ttft.tex` |
| TTFT by percentile | `paper/figures/ttft_percentiles.pdf` |
| TTFT breakdown | `paper/figures/ttft_breakdown.pdf` |
| Disk reads and recomputation table | `paper/tables/work.tex` |
| Savings figure | `paper/figures/savings.pdf` |
| Resumes that recompute table | `paper/tables/recompute_resumes.tex` |
| Time between tokens | `paper/figures/tbt_cdf.pdf` |
| CPU tier size table | `paper/tables/live35.tex` |

Every number in the text comes from these tables or from
`paper/tables/summary.json`, which holds all metrics for each run. Confidence
intervals are bootstrap intervals with a fixed seed.

Figure 1 and the trace statistics in §1 and §2 come from the public TraceLab
dataset, which is too large to include:

```bash
curl -L -o traces/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
PYTHONPATH=. .venv/bin/python -m kvplace.tracelab traces/syfi_coding_trace.jsonl.gz \
  -o traces/tracelab_claude.jsonl --provider claude --max-context 200000
uv run -q --no-project --python 3.12 --with numpy --with matplotlib \
  python analysis/wait_ccdf.py traces/tracelab_claude.jsonl
```

**From scratch (GPU days).** `examples/05_paper_runs.sh` submits every live
configuration with the settings we used. Each run writes
`results/live/<trace>_<jobid>/` with `args.json` (settings) and `node.txt`
(host, GPU, disk check), and for each policy `requests.csv` (every request
with its TTFT and end-to-end time), `metrics_delta.json` (vLLM's Prometheus
counters over the run), `server.log` and `summary.txt`. To rebuild the tables
from new runs, point the run lists at the top of `analysis/paper_tables.py`
at the new directories. Expect run-to-run variation in the tail: two
identical LRU runs in our data differ by 20x at p90 (`live70_ts0.35_7124171`
and `live70_ts0.35_7124172`).

A single configuration, for example LRU with a 12.6 GB CPU tier and a disk
throttled to 0.25 GB/s:

```bash
TRACE=traces/live/live70_ts0.35.jsonl CONFIGS=tier_lru PREDICTOR=tool-nfh2 \
  CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=2.0 DEADLINE_S=14400 \
  sbatch --gres=gpu:l40s:1 --mem=64G -t 4:30:00 scripts/pace_live.sbatch
```

Without Slurm, call `scripts/run_baselines.sh` directly with the same
variables, as `examples/04_live_demo.sh` does. The configurations are
`tier_lru` and `tier_reuse` (CPU tier plus disk tier) and `cpu_lru` and
`cpu_reuse` (CPU tier only, so evicted KV is recomputed), where `reuse` is
ReturnAware. `PREDICTOR` sets the hints every arm receives, LRU included, so
all arms see the same request traffic.

## The recorded runs

`results/live/` holds the raw output of every run in the paper:

| Runs | Paper |
|---|---|
| `live70_ts0.35_*` | §7.1 to §7.5: live70 at 12.6 and 21 GB, with a slow disk and without a disk. `7124171` and `7124172` are the repeated LRU load check, `7124914` uses the `tool-nfh2` predictor |
| `tl70_longctx_*` | §7.1 to §7.3: long contexts |
| `live35_*` | §7.6: CPU tier size and disk speed, three runs per arm |
| `paired100_*` | §7.3: earlier A100 runs with Qwen2.5-7B on Modal, at an overloaded setting |

The `args.json` files record trace paths as `research/traces/...`, because
the runs were made when this code lived in a `research/` directory of a vLLM
fork. The history of this repository is that directory's history.

## How the policy is loaded

`scripts/run_baselines.sh` starts `vllm serve` with this
`--kv-transfer-config`:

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
for hints. `ReuseAwareCachePolicy` is the policy's class name in the code.

## License

Apache License 2.0. See `LICENSE`.
