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

Usage:
    python repro/check_claims.py results/live/claims_<stamp>
    python repro/check_claims.py --recorded     # the report's own runs

The first form reads the four runs that repro/run_claims.sh wrote, named
<prefix>_tier_lru, <prefix>_tier_reuse, <prefix>_cpu_lru and
<prefix>_cpu_reuse. Exits with status 1 if a claim does not hold.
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


def check(runs: dict[str, str]) -> bool:
    s = {cfg: P.summarize(run, cfg) for cfg, run in runs.items()}
    ok = True

    def line(claim, what, value, report, holds=None):
        nonlocal ok
        mark = "" if holds is None else ("  ok" if holds else "  DOES NOT HOLD")
        ok &= holds is not False
        print(f"{claim:3} {what:44} {value:>22}   report: {report}{mark}")

    print(f"runs: {', '.join(runs.values())}\n")
    lru, ours = s["tier_lru"], s["tier_reuse"]
    for name, x in (("LRU", lru), ("ours", ours)):
        q = x["queue_mean"] / x["mean"]
        line(
            "C1",
            f"share of resume TTFT queued, {name}",
            f"{100 * q:.0f}%",
            REPORT["queued"],
            q >= 0.70,
        )
    base = P.by_session([(runs["tier_lru"], "tier_lru")])
    other = P.by_session([(runs["tier_reuse"], "tier_reuse")])
    est, lo, hi = P.paired_change(base, other)
    line(
        "C1",
        "p90 resume TTFT, ours vs LRU (not checked)",
        f"{est:+.0f}% [{lo:+.0f}, {hi:+.0f}]",
        REPORT["p90"],
    )

    d0, d1 = lru["disk_gb"], ours["disk_gb"]
    line(
        "C2",
        "disk reads, ours vs LRU (slow disk)",
        f"{d0:.0f} -> {d1:.0f} GB ({100 * (d1 / d0 - 1):+.0f}%)",
        REPORT["disk"],
        d1 < d0,
    )
    # Recomputation caused by eviction: computed prompt tokens minus the new
    # tokens every policy computes (the count with a disk, where nothing is lost).
    new = lru["recompute_mtok"]
    r0 = s["cpu_lru"]["recompute_mtok"] - new
    r1 = s["cpu_reuse"]["recompute_mtok"] - new
    line(
        "C2",
        "recomputed tokens, ours vs LRU (no disk)",
        f"{r0:.2f} -> {r1:.2f} M ({100 * (r1 / r0 - 1):+.0f}%)",
        REPORT["recompute"],
        r1 < r0,
    )

    medians = [float(np.median(x["_tbt"])) for x in s.values()]
    spread = max(medians) / min(medians) - 1
    line(
        "C3",
        "median time between tokens, all four runs",
        f"{min(medians):.1f}-{max(medians):.1f} ms",
        REPORT["tbt"],
        spread < 0.05,
    )
    print("\nall claims hold" if ok else "\nsome claims do not hold")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n", 2)[2],
    )
    ap.add_argument("prefix", nargs="?", help="results/live/claims_<stamp>")
    ap.add_argument("--recorded", action="store_true", help="check the report's runs")
    args = ap.parse_args()
    if args.recorded == bool(args.prefix):
        ap.error("give either a run prefix or --recorded")
    runs = RECORDED if args.recorded else find_runs(Path(args.prefix))
    sys.exit(0 if check(runs) else 1)


if __name__ == "__main__":
    main()
