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

## Quick start (no GPU, Linux or macOS)

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
bash examples/01_tests.sh              # unit tests
bash examples/02_reproduce_results.sh  # every table and figure from the recorded runs
bash examples/03_demo_playback.sh      # replay of a recorded live run
bash examples/04_simulator.sh          # LRU against ReturnAware in the simulator
```

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and bash. Each script
explains its output at the top. What to expect:

| Example | Time | Expected result |
|---|---|---|
| 01 | a few seconds | `55 passed`. The vLLM-backed tests of the policy itself are skipped without vLLM, and the script says so |
| 02 | 15 s | Ends with `OK: the tables and figures match the report` |
| 03 | 20 s | A timeline of hints, evictions and resumes, then a summary: 36 of 87 evictions where ours and LRU disagree |
| 04 | 10 s | With true return times, ReturnAware's p90 resume TTFT (0.76 s) is below LRU's (1.12 s) |

Without a GPU, the policy runs in the simulator (04) and in the recorded runs
(02, 03), but not live. Its own tests need vLLM, which installs only on
Linux.

## Live runs (GPU)

Live runs need Linux, one NVIDIA GPU with 48 GB (we used an L40S on Georgia
Tech's PACE-ICE cluster), 64 GB of host memory, a local disk for the disk
tier, and access to the gated `meta-llama/Llama-3.1-8B-Instruct` weights.

```bash
uv pip install -r requirements-gpu.txt   # adds vLLM 0.31.0 to the quick start's .venv
.venv/bin/hf auth login
bash examples/05_live_demo.sh   # a short live run, then its playback (about 20 min)
bash examples/06_paper_runs.sh  # every run in the report as Slurm jobs (about 115 GPU-hours)
```

`examples/06_paper_runs.sh` lists the exact settings of every experiment. To
run a single one, use `scripts/run_baselines.sh` on any GPU machine or
`scripts/pace_live.sbatch` on Slurm. The header of each explains its
variables.

## The report's results

`examples/02_reproduce_results.sh` regenerates these from `results/live/`:

| In the report | File |
|---|---|
| Resume TTFT table (`tab:ttft`) | `paper/tables/ttft.tex` |
| TTFT by percentile (`fig:pct`) | `paper/figures/ttft_percentiles.pdf` |
| TTFT breakdown (`fig:breakdown`) | `paper/figures/ttft_breakdown.pdf` |
| Disk reads and recomputation (`tab:work`) | `paper/tables/work.tex` |
| Savings figure (`fig:savings`) | `paper/figures/savings.pdf` |
| Resumes that recompute (`tab:recomp`) | `paper/tables/recompute_resumes.tex` |
| Time between tokens (`fig:tbt`) | `paper/figures/tbt_cdf.pdf` |
| CPU tier size (`tab:live35`) | `paper/tables/live35.tex` |
| Waits between calls (`fig:waits`) | `paper/figures/wait_ccdf.pdf` (needs the TraceLab dataset, see [traces/README.md](traces/README.md)) |

The tables are LaTeX fragments that use a `\ci{lo}{hi}` macro for confidence
intervals, defined in the report. `paper/tables/summary.json` holds every
metric for each run.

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
| `costs/` | The simulator's cost model, measured for Qwen2.5-7B on an A100 |
| `paper/` | The generated tables and figures |
| `docs/` | Notes from the project |

The report's LaTeX source is submitted separately. Some code on `main`
supports options the report does not use: other simulator policies and
predictors, CPU-tier baselines (`baselines.py`), the synthetic trace
generator used by the tests (`gen_synthetic.py`), the CATraces converter
(`catraces.py`) and the decode-cost scan (`decode_scan.py`).

## Names

- **ReturnAware** is our policy. Live configurations call it `tier_reuse` and
  `cpu_reuse` (with and without a disk tier), the simulator `reuse_evict`,
  the code `ReuseAwareCachePolicy`, and the report "Ours".
- **LRU** is vLLM's default policy. **Oracle** is ReturnAware given each
  session's true return time.
- **`tool-nfhc`** is our predictor: it predicts each pause from the median
  recent duration of the tool the agent just called. **`tool-nfh2`** differs
  only when a session ends in a context compaction or hits the context limit. Our policy used `tool-nfh2` in the
  live35 runs. The LRU runs record `tool-nfh2` too, but LRU ignores hints.
- **live35**, **live70** and the **long-context** trace replay 35 and 70
  TraceLab sessions. **TraceLab** is a public dataset of coding-agent
  sessions.
- **Time scale** multiplies a trace's arrival times and tool waits: 2.0 means
  half the load. It is unrelated to the `ts0.35` in live70's file name, which
  is the token scale used to shrink contexts.
- **Resume TTFT** is the time from a returning session's request to its first
  output token. **TBT** is the time between output tokens.

## Branches

| Branch | Contents |
|---|---|
| `main` | This artifact |
| `exploration/prefetch-and-restore` | Prefetching KV from disk and timing restores to the GPU. Dropped: prefetch paid only with near-exact predictions |
| `exploration/simulator-sweeps` | Simulator sweeps that shaped the question before the live runs |
| `exploration/context-and-retention` | Context limits, swapping, fleet retention and multi-GPU notes |
| `exploration/modal-runs` | Modal launchers, cost measurements, and the early A10G and L4 runs |
| `archive/pre-cleanup` | The whole project before this cleanup, including slides and planning notes |

Each `exploration/*` branch is `main` plus that direction's code, notes and
results, described in its last commit message.

## Known limitations

- The live35 and live70 traces are committed as the reference inputs: the
  options used to build them from TraceLab were not recorded.
- The report's trace statistics and Figure 1 need the 100 MB TraceLab
  dataset, which is not included.
- Reproducing every live run takes about 115 GPU-hours.

## License

Apache License 2.0. See `LICENSE`.
