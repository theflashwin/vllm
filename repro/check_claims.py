"""Check the report's main claims against a set of live runs.

The report's claims, and what this script checks for each:

  C1  Resume TTFT is dominated by waiting in vLLM's queue (mostly for GPU
      memory), which a CPU-tier policy cannot shorten. Holds if queueing is
      at least 70% of mean resume TTFT under both policies (report: 80-90%).
      Also printed, for reference: the change in p90 resume TTFT with a 95%
      paired bootstrap interval. It is noisy between runs, so it is not
      pass/fail.
  C2  Our policy reduces disk reads (with a slow disk tier) and recomputation
      (without a disk tier) against LRU. Holds if both are lower under our
      policy (report: -30% and -32% at this CPU tier size).
  C3  Our policy does not change decode speed. Holds if median time between
      tokens differs by less than 5% (report: 28.1-28.6 ms in every run).

  H   The hypothesis: p90 resume TTFT at least 10% lower under our policy.
      Printed for each repetition and pooled, with 95% paired bootstrap
      intervals over sessions, but not pass/fail: the report finds it holds
      only in this configuration, and single runs vary.

Usage:
    python repro/check_claims.py results/live/claims_<stamp>
    python repro/check_claims.py --recorded     # the report's own runs
    python repro/check_claims.py --recorded results/live/claims_<stamp>_r*

Each prefix names one repetition of the four runs that repro/run_claims.sh
writes: <prefix>_tier_lru, <prefix>_tier_reuse, <prefix>_cpu_lru and
<prefix>_cpu_reuse. With several repetitions, C1 to C3 must hold in every
one, and the p90 change is also pooled over all of them. Exits with status 1
if a claim does not hold.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import paper_tables as P  # noqa: E402

CONFIGS = ("tier_lru", "tier_reuse", "cpu_lru", "cpu_reuse")
# The report's runs of the same four configurations (live70, 12.6 GB CPU tier).
RECORDED = {
    "tier_lru": "live70_ts0.35_7124913",
    "tier_reuse": "live70_ts0.35_7131805",
    "cpu_lru": "live70_ts0.35_7131824",
    "cpu_reuse": "live70_ts0.35_7131825",
}
REPORT = {
    "p90": "-44% [-61, -26]",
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


def check(reps: list[dict[str, str]]) -> bool:
    s = [{cfg: P.summarize(run, cfg) for cfg, run in rep.items()} for rep in reps]
    ok = True

    def line(claim, what, value, report, holds=None):
        nonlocal ok
        mark = "" if holds is None else ("  ok" if holds else "  DOES NOT HOLD")
        ok &= holds is not False
        print(f"{claim:3} {what:46} {value:>24}   report: {report}{mark}")

    for i, rep in enumerate(reps, 1):
        print(f"repetition {i}: {', '.join(rep.values())}")
    print()

    queued = [
        x[cfg]["queue_mean"] / x[cfg]["mean"]
        for x in s
        for cfg in ("tier_lru", "tier_reuse")
    ]
    line(
        "C1",
        "share of resume TTFT queued, both policies",
        f"{100 * min(queued):.0f}-{100 * max(queued):.0f}%",
        REPORT["queued"],
        min(queued) >= 0.70,
    )

    disk = [pct(x["tier_reuse"]["disk_gb"], x["tier_lru"]["disk_gb"]) for x in s]
    line(
        "C2",
        "disk reads, ours vs LRU (slow disk)",
        ", ".join(f"{d:+.0f}%" for d in disk),
        REPORT["disk"],
        max(disk) < 0,
    )
    # Recomputation caused by eviction: computed prompt tokens minus the new
    # tokens every policy computes (the count with a disk, where nothing is lost).
    recomp = []
    for x in s:
        new = x["tier_lru"]["recompute_mtok"]
        recomp.append(
            pct(
                x["cpu_reuse"]["recompute_mtok"] - new,
                x["cpu_lru"]["recompute_mtok"] - new,
            )
        )
    line(
        "C2",
        "recomputed tokens, ours vs LRU (no disk)",
        ", ".join(f"{r:+.0f}%" for r in recomp),
        REPORT["recompute"],
        max(recomp) < 0,
    )

    medians = [float(np.median(v["_tbt"])) for x in s for v in x.values()]
    line(
        "C3",
        "median time between tokens, all runs",
        f"{min(medians):.1f}-{max(medians):.1f} ms",
        REPORT["tbt"],
        max(medians) / min(medians) - 1 < 0.05,
    )

    def change(sets):
        base = P.by_session([(r["tier_lru"], "tier_lru") for r in sets])
        other = P.by_session([(r["tier_reuse"], "tier_reuse") for r in sets])
        est, lo, hi = P.paired_change(base, other)
        return f"{est:+.0f}% [{lo:+.0f}, {hi:+.0f}]"

    for i, rep in enumerate(reps, 1):
        what = "p90 resume TTFT, ours vs LRU" + (f", rep. {i}" if len(reps) > 1 else "")
        line("H", what, change([rep]), REPORT["p90"])
    if len(reps) > 1:
        line("H", "p90 resume TTFT, ours vs LRU, pooled", change(reps), REPORT["p90"])
    print("\nall claims hold" if ok else "\nsome claims do not hold")
    return ok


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
    reps = ([RECORDED] if args.recorded else []) + [
        find_runs(Path(p)) for p in args.prefix
    ]
    sys.exit(0 if check(reps) else 1)


if __name__ == "__main__":
    main()
