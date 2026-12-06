# ReturnAware: agent-aware KV cache eviction for vLLM

Artifact for the CS 6222 (Fall 2026) report *When Does Agent-Aware KV Cache
Eviction Help? A Live Study at vLLM's CPU/Disk Boundary* (Group 11: Datta
Kansal, Jason Mo).

Coding agents pause between model calls to run tools, and while they pause,
vLLM moves their KV cache from GPU memory to CPU memory and then to disk,
always evicting the least recently used session. **ReturnAware** is an
eviction policy for vLLM's CPU tier that evicts the session predicted to
return last instead, using a hint the agent client sends after each response.
It plugs into an unmodified vLLM 0.31.0, and nothing in vLLM is patched.

## Quick start (no GPU, any OS)

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
bash examples/01_tests.sh              # unit tests, 15 s
bash examples/02_reproduce_results.sh  # every table and figure from the recorded runs, 15 s
bash examples/03_demo_playback.sh      # replay of a recorded live run, 1 min
bash examples/04_simulator.sh          # LRU against ReturnAware in the simulator, 10 s
```

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Each script explains
its output at the top.

## Live runs (GPU)

Live runs need Linux, one NVIDIA GPU with 48 GB (we used an L40S on Georgia
Tech's PACE-ICE cluster), 64 GB of host memory, a local disk for the disk
tier, and access to the gated `meta-llama/Llama-3.1-8B-Instruct` weights.

```bash
uv venv --python 3.12 && uv pip install -r requirements-gpu.txt   # adds vLLM 0.31.0
.venv/bin/hf auth login
bash examples/05_live_demo.sh   # a 15-minute live run, then its playback
bash examples/06_paper_runs.sh  # every run in the report, as 58 Slurm jobs of 1 to 3.5 h
```

`examples/06_paper_runs.sh` lists the exact settings of every experiment. To
run a single one, see `scripts/run_baselines.sh` (any GPU machine) or
`scripts/pace_live.sbatch` (Slurm).

## What is where

| Path | Contents |
|---|---|
| `kvplace/vllm_policy.py` | The policy: evicts the session predicted to return last |
| `kvplace/hints.py`, `kvplace/predictors.py` | The hint sent after each response, and how its return time is predicted |
| `kvplace/replay.py` | Replays a trace against a live vLLM server and records every request |
| `kvplace/slow_disk.py` | vLLM's disk tier, slowed to a set bandwidth to emulate network storage |
| `kvplace/sim.py` | A simulator of the GPU, CPU and disk tiers, used to choose live settings |
| `kvplace/demo.py` | Plays back a run recorded with `DEMO=1` |
| `scripts/` | Start vLLM with a configuration and run the replay, directly or on Slurm |
| `analysis/` | Turn the recorded runs into the report's tables and figures |
| `traces/` | The replayed traces ([details](traces/README.md)) |
| `results/live/` | Every live run in the report ([details](results/README.md)) |
| `paper/` | The generated tables and figures used in the report |
| `docs/` | Notes from the project |

The report's LaTeX source is submitted separately. Earlier directions we
explored and dropped (prefetching, restore timing, context limits, simulator
sweeps, Modal runs) are on the `exploration/*` branches, and the full
pre-cleanup project is on `archive/pre-cleanup`.

## Names

The policy appears under several names: `tier_reuse` and `cpu_reuse` in live
configurations (with and without a disk tier), `reuse_evict` in the
simulator, `ReuseAwareCachePolicy` in the code, and "Ours" in the report.
**LRU** is vLLM's default policy and **Oracle** is ReturnAware given true
return times. The predictor **`tool-nfhc`** predicts each pause from the
median recent duration of the tool the agent just called, and **`tool-nfh2`** is a
variant used in some runs. **Resume TTFT** is the time from a returning
session's request to its first output token, and **TBT** the time between
output tokens.

## License

Apache License 2.0. See `LICENSE`.
