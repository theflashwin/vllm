# Live vLLM runs (A100, 2026-10-29)

Setup: Qwen2.5-7B-Instruct on vLLM 0.31.0, one Modal A100. OffloadingConnector with a CPU tier
(11.01 GB = 12000 blocks) and an fs disk tier (O_DIRECT, local disk). 8000 GPU blocks, block 16.
Trace `paired100.jsonl`: 100 TraceLab sessions, 1727 turns, time scale 0.2, predictor `tool-nfh2`.
Each run sends 3454 requests (turns and post-response hint requests). The GPU tier is vLLM's own LRU
in both configs. Only the CPU tier policy differs: built-in `lru` vs `ReuseAwareCachePolicy`.

Run A ran ours first, then LRU. Our half of run A hit the slow-evict bug (below), so it was rerun as
A2. Run B ran LRU first, then ours.

## Results

| Run | Resume TTFT p50 / p90 / p99 (s) | Recomputed prompt tokens | Disk (fs) reads | Promotion alloc failures |
|---|---|---|---|---|
| A LRU | 18.3 / 34.3 / 45.6 | 2.42M | 2.35 TB | 3164 |
| A2 ours | 17.9 / 34.4 / 47.0 | 1.75M | 1.53 TB | 1093 |
| B LRU | 18.1 / 35.7 / 45.7 | 2.29M | 2.29 TB | 3274 |
| B ours | 18.0 / 35.2 / 43.1 | 1.77M | 1.51 TB | 1015 |

- **The cache savings hold in both orders:** recomputed tokens fall 23–28%, disk reads fall 34–35%, and
  promotion failures fall 65–69%.
- **Latency is the same (within about 1 s at every percentile):** the server is limited by GPU memory.
  A request's whole context must be on the GPU, so only 5–7 requests run at once while about 50 wait.
  That wait dominates TTFT and is the same under either CPU policy.
- **Hints reach the policy:** 3453 of 3454 requests were received with their hint. The fs tier uses
  O_DIRECT, with no buffered-I/O fallback warning.

## Bug found and fixed: slow `evict()`

The first version of `ReuseAwareCachePolicy.evict` scored every evictable chunk (about 12k) on every
call. vLLM calls it from the scheduler, often for one chunk at a time. The first run A of ours had
`kv_offload_lookup_sync_delay` totalling 8689 s (LRU: 201 s). TTFT p50 was 232 s, and the run took
2.9 h instead of 33 min. Its cache numbers were still good (1.94M recomputed tokens), so this was
purely a speed problem.

The fix indexes evictable chunks per owner (session, shared, or unowned) in lazy LRU heaps, and merges
owners by the score of their next chunk. Unowned chunks are held in both oldest-store and newest-store
order, because their score is V-shaped in store time. Checks run in vLLM 0.31 on Modal CPU:
- All 8 policy tests pass.
- On identical cache state, it picks the same victims as the old rule on 2396/2396 calls.
- A single-chunk store costs 118 µs, against 31 µs for LRU and 4940 µs for the old version.
- Live, sync delay is 201 s, the same as LRU.

## Live vs simulator

Simulator setup: `paired100`, `costs_a100.json`, 8000 GPU / 12000 CPU blocks, `--contend-sec --write-model shared`.

| | Sim LRU | Sim ours | Live LRU (A/B) | Live ours (A2/B) |
|---|---|---|---|---|
| Resume TTFT p50 | 0.08 s | 0.05 s | 18.3 / 18.1 s | 17.9 / 18.0 s |
| Resume TTFT p90 | 19.9 s | 6.0 s | 34.3 / 35.7 s | 34.4 / 35.2 s |
| Prefix served from GPU | 94% | 92% | 56% | 56–57% |

- **The simulator gets the direction of the cache effect right:** ours reads less from disk. In the
  simulator, the share of resume blocks served from disk falls 4.3% → 3.6%. Live, disk bytes fall 35%.
- **It misses GPU memory queueing:** the simulator has no GPU working-set pinning. Live, the GPU keeps
  far less prefix (56% vs 94%), and requests wait for GPU memory. That's why live p50 is about 18 s
  rather than 0.1 s, and why the simulator's p90 gap (19.9 → 6.0 s) doesn't appear live.
- **At time scale 1.0 (5× less load):** the simulator predicts almost no p90 difference (0.22 vs
  0.22 s). Lower load alone wouldn't show a latency gain at these sizes.

## Other runs

- `smoke20_a100`: 20 sessions with the old sizes (3000 GPU blocks, 10 GB CPU), before the logging fix.
  TTFT p50 is 12.6 s (LRU) vs 13.6 s (ours), both GPU-queue bound.
- `smoke20_l4`: the same, on an L4. TTFT p50 is 62 s / 125 s, so the L4 is too slow at this load. No
  L4 paired runs were done.

## Files

- `paired100_{a,a2,b}_a100/<cfg>/`: requests.csv, metrics_delta.json, server.log, summary.txt; args.json per run.
- `paired100_a_a100/tier_reuse/`: the pre-fix (slow-evict) run, kept for the bug writeup.
- `sim/paired100_ts{0.2,1.0}.json`: simulator outputs.
