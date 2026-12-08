"""Compare a set of live runs with the report's hypothesis and main claims.

For each, prints the value measured from the given runs next to the value in
the report:

  Hypothesis  p90 resume TTFT under our policy against LRU, with a 95% paired
              bootstrap interval over sessions (the report's hypothesis is a
              cut of at least 10%)
  Claim 1     share of resume TTFT spent waiting in vLLM's queue, mostly for
              GPU memory (report: 80-90%)
  Claim 2     disk reads with a slow disk tier, and recomputed tokens without
              one, under our policy against LRU (report: -30% and -32%)
  Claim 3     median time between tokens across the runs (report: 28.1-28.6 ms)

Usage:
    python repro/check_claims.py results/live/claims_<stamp>
    python repro/check_claims.py --recorded     # the report's own runs
    python repro/check_claims.py --recorded results/live/claims_<stamp>_r*

Each prefix names one repetition of the four runs that repro/run_claims.sh
writes: <prefix>_tier_lru, <prefix>_tier_reuse, <prefix>_cpu_lru and
<prefix>_cpu_reuse. With several repetitions, values are listed per
repetition, and the p90 change is also pooled over all of them.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import paper_tables as P  # noqa: E402

CONFIGS = ("tier_lru", "tier_reuse", "cpu_lru", "cpu_reuse")
# The report's runs of the same configurations (live70, 12.6 GB CPU tier): one
# full repetition, and a second of the two runs with the slow disk.
RECORDED = [
    {
        "tier_lru": "live70_ts0.35_7124913",
        "tier_reuse": "live70_ts0.35_7131805",
        "cpu_lru": "live70_ts0.35_7131824",
        "cpu_reuse": "live70_ts0.35_7131825",
    },
    {
        "tier_lru": "live70_ts0.35_7585195",
        "tier_reuse": "live70_ts0.35_7585196",
    },
]
REPORT = {
    "p90": "-38% [-52, -25]",
    "queued": "80-90%",
    "disk": "-30%",
    "recompute": "-32%",
    "tbt": "28.1-28.6 ms",
}


def find_runs(prefix: Path) -> dict[str, str]:
    runs = {}
    for cfg in CONFIGS:
        d = Path(f"{prefix}_{cfg}")
        if not (d / cfg / "requests.csv").exists():
            sys.exit(
                f"missing {d}/{cfg}/requests.csv: has repro/run_claims.sh finished "
                f"all four jobs? (squeue -u $USER)"
            )
        try:
            d.resolve().relative_to(P.LIVE)
        except ValueError:
            sys.exit(f"{d} must be under {P.LIVE}")
        runs[cfg] = d.name
    return runs


def pct(new: float, base: float) -> float:
    return 100 * (new / base - 1)


def check(reps: list[dict[str, str]]) -> None:
    s = [{cfg: P.summarize(run, cfg) for cfg, run in rep.items()} for rep in reps]

    def line(label, what, value, paper):
        print(f"{label:11} {what:50} run: {value:<22} paper: {paper}")

    for i, rep in enumerate(reps, 1):
        print(f"repetition {i}: {', '.join(rep.values())}")
    print()

    def change(sets):
        base = P.by_session([(r["tier_lru"], "tier_lru") for r in sets])
        other = P.by_session([(r["tier_reuse"], "tier_reuse") for r in sets])
        est, lo, hi = P.paired_change(base, other)
        return f"{est:+.0f}% [{lo:+.0f}, {hi:+.0f}]"

    for i, rep in enumerate(reps, 1):
        suffix = f", repetition {i}" if len(reps) > 1 else ""
        line(
            "Hypothesis",
            "p90 resume TTFT, ours vs LRU" + suffix,
            change([rep]),
            REPORT["p90"],
        )
    if len(reps) > 1:
        line(
            "Hypothesis",
            "p90 resume TTFT, ours vs LRU, pooled",
            change(reps),
            REPORT["p90"],
        )

    queued = [
        x[cfg]["queue_mean"] / x[cfg]["mean"]
        for x in s
        for cfg in ("tier_lru", "tier_reuse")
    ]
    line(
        "Claim 1",
        "share of resume TTFT queued",
        f"{100 * min(queued):.0f}-{100 * max(queued):.0f}%",
        REPORT["queued"],
    )

    full = [x for x in s if "cpu_lru" in x]
    disk = [pct(x["tier_reuse"]["disk_gb"], x["tier_lru"]["disk_gb"]) for x in s]
    line(
        "Claim 2",
        "disk reads, ours vs LRU (slow disk)",
        ", ".join(f"{d:+.0f}%" for d in disk),
        REPORT["disk"],
    )
    # Recomputation caused by eviction: computed prompt tokens minus the new
    # tokens every policy computes (the count with a disk, where nothing is lost).
    recomp = []
    for x in full:
        new = x["tier_lru"]["recompute_mtok"]
        recomp.append(
            pct(
                x["cpu_reuse"]["recompute_mtok"] - new,
                x["cpu_lru"]["recompute_mtok"] - new,
            )
        )
    line(
        "Claim 2",
        "recomputed tokens, ours vs LRU (no disk)",
        ", ".join(f"{r:+.0f}%" for r in recomp),
        REPORT["recompute"],
    )

    medians = [float(np.median(v["_tbt"])) for x in s for v in x.values()]
    line(
        "Claim 3",
        "median time between tokens",
        f"{min(medians):.1f}-{max(medians):.1f} ms",
        REPORT["tbt"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n", 2)[2],
    )
    ap.add_argument("prefix", nargs="*", help="results/live/claims_<stamp>")
    ap.add_argument(
        "--recorded", action="store_true", help="include the report's own runs"
    )
    args = ap.parse_args()
    if not args.recorded and not args.prefix:
        ap.error("give one or more run prefixes, or --recorded")
    reps = (RECORDED if args.recorded else []) + [
        find_runs(Path(p)) for p in args.prefix
    ]
    check(reps)


if __name__ == "__main__":
    main()
