# Traces

Each line of a trace is one agent session: its start time and, for each model
call, the new input tokens, the output tokens, and the tool called afterwards
with its duration. All traces come from TraceLab, a public dataset of Claude
Code and Codex sessions, converted with `kvplace.tracelab`, which samples
sessions, scales token counts (`--token-scale`, the `ts0.35` in live70's name)
and caps contexts and waits.

| Trace | Sessions | Used for |
|---|---|---|
| `live/live70_ts0.35.jsonl` | 70 | The main live runs |
| `live/live35.jsonl` | 35 | The CPU tier size and disk speed runs |
| `tl70/tl70_longctx.jsonl` | 70 | The long-context runs |
| `live/demo12.jsonl` | 12 | The demo: live70's first 12 sessions, starts compressed by `kvplace.demo trace` |

These files are the exact inputs of the live runs. The options used for
live35 and live70 were not recorded, so the files are the reference. The
long-context trace was built with:

```bash
curl -L -o traces/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
PYTHONPATH=. .venv/bin/python -m kvplace.tracelab traces/syfi_coding_trace.jsonl.gz \
  --provider claude --rebase-rate 0.02 --sessions 70 --seed 1 \
  --token-scale 0.3 --max-context 64000 --max-gap-s 600 -o traces/tl70/tl70_longctx.jsonl
```

The report's Figure 1 and trace statistics use the whole dataset (100 MB, not
included):

```bash
PYTHONPATH=. .venv/bin/python -m kvplace.tracelab traces/syfi_coding_trace.jsonl.gz \
  -o traces/tracelab_claude.jsonl --provider claude --max-context 200000
.venv/bin/python analysis/wait_ccdf.py traces/tracelab_claude.jsonl
```

This prints 5,543 sessions, waits of 0.12 s at the median, 52 s at p90 and
1,233 s at p99, and a median context of 72k tokens, and rewrites
`paper/figures/wait_ccdf.pdf`.
