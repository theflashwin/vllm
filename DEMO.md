# Recorded PACE demo

One live vLLM run on an L40S with our policy, played back as a readable feed
for a screen recording (about 1.5 to 2 minutes of video).

The demo shows the mechanism, not a speedup:

1. The agent client sends a hint after each response: which tool is running
   and when the session should be back.
2. When the CPU tier fills, the policy evicts the session predicted to return
   last. The same log line names the session LRU would have evicted.
3. When a session LRU would have evicted comes back, ours still holds it in
   CPU memory.

Close on slides 10 and 11: this saves disk reads, but resume TTFT barely
moves, because most of it is waiting for GPU memory.

## The run

`traces/live/demo12.jsonl` holds the first 12 sessions of
`live70_ts0.35.jsonl` with start times multiplied by 0.15. All 12 start within
2 minutes, so the 12.6 GB CPU tier fills early. The other settings match
slide 10: 12.6 GB CPU tier, disk limited to 0.25 GB/s, 3,800 GPU blocks.

```bash
PYTHONPATH=research .venv/bin/python -m kvplace.demo trace research/traces/live/live70_ts0.35.jsonl \
  research/traces/live/demo12.jsonl --sessions 12 --start-scale 0.15
```

With `DEMO=1`, `scripts/run_baselines.sh` sets `KVPLACE_DEMO_LOG` for the
policy (`policy_events.jsonl`: hints, and each eviction with LRU's pick) and
passes `--events` to the replay client (`client_events.jsonl`: turns, and hints
with the tool and the true wait). LRU's pick costs a scan of the CPU tier on
each eviction, so `DEMO=1` is for demos only, not measurement runs.

## On PACE

From the repo root on PACE, with this branch checked out (setup as in
`scripts/pace_live.sbatch`):

```bash
TRACE=research/traces/live/demo12.jsonl CONFIGS=tier_reuse PREDICTOR=tool-nfhc CPU_BYTES=12582912000 DISK_GB_S=0.25 TIME_SCALE=1.0 DEADLINE_S=900 DEMO=1 RUN=demo12 sbatch -J kvplace-demo --gres=gpu:l40s:1 --mem=64G -t 0:45:00 research/scripts/pace_live.sbatch
```

The server takes about 3 minutes to start; the replay stops after 15 minutes.
Check the result before copying it:

```bash
ls research/results/live/demo12/tier_reuse/
PYTHONPATH=research .venv/bin/python -m kvplace.demo view research/results/live/demo12/tier_reuse --speed 0 | tail -6
```

The summary should show hints read by the policy equal to hints sent, and
some evictions where ours and LRU disagree. If there are none, the CPU tier did
not fill: lower `CPU_BYTES` (for example 8 GB) and rerun.

## Record

Copy the run to the laptop:

```bash
rsync -av <user>@login-ice.pace.gatech.edu:<repo on PACE>/research/results/live/demo12 research/results/live/
```

Play it back in a large-font terminal and screen-record it (QuickTime: File >
New Screen Recording):

```bash
PYTHONPATH=research .venv/bin/python -m kvplace.demo view research/results/live/demo12/tier_reuse --speed 8
```

- `--speed` sets the playback rate; quiet stretches are cut to `--max-pause`
  (1.5 s).
- `--min-wait 20` hides waits shorter than 20 s; `--all` shows everything.
- `--until-s 600` stops at 10 minutes of run time.

Say in the talk, and on a caption, that this is a recorded run played back at
8x. The header shows the node, GPU and settings from `node.txt`.

## Narration (about 90 s)

Session names below are placeholders; use the ones in your recording.

- "This is vLLM serving 12 coding-agent sessions from TraceLab on one L40S at
  PACE, with our policy on the CPU tier. Time is sped up 8 times."
- At a hint line: "After each response, the agent client tells the server
  which tool is running and when the session should be back. Here S01 is
  waiting on the user, so it won't be back for minutes."
- At the first red/green eviction: "CPU memory is full. Ours evicts the session
  that is predicted to come back last. In the same call, LRU would have evicted
  S04, which is about to resume."
- At a green resume line: "S04 is back. LRU would have pushed it out to disk;
  ours still has it in CPU memory."
- At a yellow line, if one shows: "Predictions miss too: ours evicted this one
  and it came back."
- At the summary: "Across the full runs, this cuts disk reads by up to 30%.
  But resume TTFT barely changes, and the next slide shows why."
