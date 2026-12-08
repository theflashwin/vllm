# Recorded live runs

Each directory in `live/` is one job: `args.json` (settings), `node.txt`
(host, GPU, disk check and code commit, missing for the A100 runs), and for each policy a subdirectory with
`requests.csv` (every request, with its TTFT and end-to-end time),
`metrics_delta.json` (vLLM's counters over the run), `server.log` and
`summary.txt`. `analysis/paper_tables.py` lists which runs feed each table.

| Runs | What they are |
|---|---|
| `live70_ts0.35_*` | live70 with 12.6 and 21 GB CPU tiers, with a disk throttled to 0.25 GB/s or without a disk |
| `tl70_longctx_*` | Long contexts, 21 GB CPU tier, the node's own disk |
| `live35_*` | CPU tier size and disk speed: 4.2 or 32 GB, the node's disk or 0.5 or 0.25 GB/s, three runs per policy. Our policy used `tool-nfh2` here |
| `demo12` | The demo run, with the policy's and the client's event logs for `kvplace.demo` |
| `paired100_*` | Earlier A100 runs with Qwen2.5-7B, at an overloaded setting |

Details for anyone reading the raw runs (not needed to reproduce the results):

- In the 21 GB slow-disk setting, `7131811`, `7131812` and `7131813` share one
  device for disk reads and writes (`disk_shared` in `args.json`) and the
  others do not. The report pools them.
- `7585195` and `7585196` repeat LRU and our policy at 12.6 GB with the slow
  disk. The report pools them with `7124913` and `7131805`.
- The runs numbered `7124*` ran at an earlier commit than the `7131*` runs.
  The changes in between added the shared-disk option and the `tool-nfhc`
  predictor, and do not affect LRU.
- `7124171` and `7124172` are LRU at a 4.2 GB CPU tier with time scales 1.0
  and 2.0: the load check that chose time scale 2.0. `7124914` and `7124916`
  are our policy with `tool-nfh2`.
- The A100 runs (`paired100_*`) were launched on Modal with
  `scripts/modal/modal_live.py`, which is on the `exploration/modal-runs`
  branch. Their trace is not included, so they cannot be rerun from `main`.
- `paired100_a`'s `tier_reuse` ran the first version of the policy, which
  scored every chunk on each eviction and stalled vLLM's scheduler.
  `paired100_a2` repeats it with the per-session index. The A100 numbers in
  the report come from
  `python analysis/live_table.py results/live/paired100_*`.
- `args.json` records trace paths as `research/traces/...`, and `node.txt`
  and `vllm_commit.txt` record commits of the vLLM fork where this code lived
  in a `research/` directory. This repository keeps that directory's history
  under new commit IDs. New runs write `commit.txt` instead. The fork commits
  correspond to these commits here:

  | Fork commit | This repository | Runs |
  |---|---|---|
  | `da48000f58` | `dc34d00` Emulate a slow disk tier with DISK_GB_S | `live70_ts0.35_7124*`, `live35_7096*` |
  | `4bb948fc4b` | `9ad8873` Turn off the FlashInfer sampler on PACE | `live35_697*` |
  | `41c463703d` | `aabcfa5` Flag compaction ends final in tool-nfhc | `live70_ts0.35_7131*`, `tl70_longctx_*` |
  | `c24f1ccc9a` | `56e26c0` Recorded PACE demo of hints and evictions | `demo12`, `live70_ts0.35_7585195`, `live70_ts0.35_7585196` |
