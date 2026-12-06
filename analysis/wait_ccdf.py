"""Figure 1 and the trace statistics in Sections 1-2 of the paper.

Reads a trace converted from the public TraceLab dataset (see README.md) and
prints the wait and context percentiles, then plots the complementary CDF of
the wait between model calls to paper/figures/wait_ccdf.pdf.

    uv run -q --no-project --python 3.12 --with numpy --with matplotlib \
        python analysis/wait_ccdf.py traces/tracelab_claude.jsonl
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvplace.trace import read_trace  # noqa: E402

KIB_PER_TOKEN = 128  # Llama 3.1 8B: 32 layers, 8 KV heads of 128, bf16


def main(path: str) -> None:
    sessions = read_trace(path)
    waits = np.array([t.tool_duration_s for s in sessions for t in s.turns[:-1]])
    ctx = np.array([s.prompt_lengths()[-1] for s in sessions])
    p50, p90, p99 = np.percentile(waits, [50, 90, 99])
    print(f"{len(sessions)} sessions, {len(waits)} waits")
    print(f"wait between calls: p50 {p50:.2f} s, p90 {p90:.0f} s, p99 {p99:.0f} s")
    for q in (50, 90, 99):
        tok = np.percentile(ctx, q)
        gib = tok * KIB_PER_TOKEN / 2**20
        print(f"context p{q}: {tok / 1e3:.0f}k tokens, {gib:.1f} GiB")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = np.sort(waits[waits > 0])
    ccdf = 1 - np.arange(len(w)) / len(w)
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    ax.loglog(w, ccdf, color="#1f77b4", lw=1.2)
    for q, v in ((90, p90), (99, p99)):
        ax.axvline(v, ls=":", c="k", lw=0.6)
        ax.text(v * 1.1, 0.3, f"p{q}", fontsize=6)
    ax.set_xlabel("Wait between model calls (s)")
    ax.set_ylabel("Fraction of waits longer")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "paper" / "figures" / "wait_ccdf.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": None,
            "Producer": None,
        },
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
