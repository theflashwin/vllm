# ReturnAware: agent-aware KV cache eviction for vLLM

 *When Does Agent-Aware KV Cache Eviction Help? A Live Study at vLLM's CPU/Disk Boundary* (Group 11: Datta
Kansal, Jason Mo).

Coding agents pause between model calls to run tools, and while they pause,
vLLM moves their KV cache from GPU memory to CPU memory and then to disk,
always evicting the least recently used session. **ReturnAware** is an
eviction policy for vLLM's CPU tier that evicts the session predicted to
return last instead, using a hint the agent client sends after each response.
It plugs into an unmodified vLLM 0.31.0.

## Quick start (no GPU, Linux or macOS)

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and bash.

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
bash examples/01_tests.sh              # unit tests
bash examples/02_reproduce_results.sh  # every table and figure from the recorded runs 
bash examples/03_demo_playback.sh      # replay of a recorded live run 
bash examples/04_simulator.sh          # LRU against ReturnAware in the simulator 
```

## Live runs (GPU)

We ran every experiment on Georgia Tech's PACE-ICE cluster: one NVIDIA L40S
(48 GB) per job, 64 GB of host memory, and a local disk for the disk tier
with up to 300 GB free per job. The software is vLLM 0.31.0 from PyPI with
`meta-llama/Llama-3.1-8B-Instruct`, whose weights are gated on Hugging Face.

```bash
uv pip install -r requirements-gpu.txt  
.venv/bin/hf auth login
bash examples/05_live_demo.sh            
```

`scripts/run_baselines.sh` runs one experiment on any GPU machine and
`scripts/pace_live.sbatch` submits one on Slurm. 

## Reproducing the main claims

The report tests whether evicting the sessions predicted to return last cuts
p90 resume TTFT by at least 10% against LRU. Its main claims:

1. 80-90% of resume TTFT is spent waiting in vLLM's queue, mostly for
   GPU memory, which a CPU-tier policy cannot shorten.
2. The policy cuts disk reads (-30%) and recomputation (-32%).
3. The policy does not change time between tokens.

One experiment covers all three claims and the hypothesis: live70 with a
12.6 GB CPU tier, LRU against ReturnAware, with a disk throttled to
0.25 GB/s and without a disk. It is four Slurm jobs of about 3.5 hours each, run in parallel:

```bash
bash repro/run_claims.sh                    
.venv/bin/python repro/check_claims.py results/live/claims_<stamp>   # once all jobs finish
```

`check_claims.py` prints the hypothesis (the p90 change with its 95%
interval) and each claim, with the value from the runs next to the paper's.
`--recorded` runs it on the report's own runs. `run_claims.sh --local` runs
the jobs one after another without Slurm. `examples/06_paper_runs.sh` reruns
every experiment in the report (about 115 GPU-hours).

## Figures and tables

`examples/02_reproduce_results.sh` regenerates every figure and table from the
recorded runs, and prints `OK` if they match the committed copies.
`analysis/paper_tables.py` lists the runs behind each one.

| Report | Output file | Runs |
|---|---|---|
| Figure 1 | `paper/figures/wait_ccdf.pdf` | TraceLab dataset, see [traces/README.md](traces/README.md) |
| Table 3 | `paper/tables/ttft.tex` | live70 and long contexts, all settings, and live35 with the native disk |
| Figure 3 | `paper/figures/ttft_percentiles.pdf` | live70, 12.6 GB, slow disk |
| Figure 4 | `paper/figures/ttft_breakdown.pdf` | live70, slow disk |
| Table 4, Figure 5 | `paper/tables/work.tex`, `paper/figures/savings.pdf` | live70 and long contexts |
| Table 5 | `paper/tables/recompute_resumes.tex` | live70, no disk |
| Figure 6 | `paper/figures/tbt_cdf.pdf` | live70, all settings |
| Table 6 | `paper/tables/live35.tex` | live35 |


## File Structure

| Path | Contents |
|---|---|
| `kvplace/vllm_policy.py` | The policy (`ReuseAwareCachePolicy` in the code) |
| `kvplace/hints.py`, `kvplace/predictors.py` | The hint sent after each response, and how its return time is predicted |
| `kvplace/replay.py` | Replays a trace against a live vLLM server and records every request |
| `kvplace/slow_disk.py` | vLLM's disk tier, slowed to a set bandwidth |
| `kvplace/sim.py` | Simulator of the GPU, CPU and disk tiers, used to choose live settings |
| `kvplace/demo.py` | Plays back a run recorded with `DEMO=1` |
| `scripts/`, `repro/`, `analysis/` | Run experiments, check the claims, make the figures and tables |
| `traces/`, `results/live/` | Replayed traces and every recorded run ([traces](traces/README.md), [runs](results/README.md)) |
| `costs/` | The simulator's cost model, measured for Qwen2.5-7B on an A100 |

