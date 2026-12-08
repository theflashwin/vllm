"""Every table and figure in the paper, from the saved live runs.

Reads results/live/<run>/<arm>/{requests.csv,metrics_delta.json} and
args.json, and writes LaTeX tables to paper/tables/ and PDF figures to
paper/figures/. Resume TTFT covers turns after the first; TBT is
(e2e - TTFT) / (output tokens - 1) for turns with at least two output tokens.
Intervals are 95% bootstrap intervals over sessions; changes against LRU
resample the same sessions for both policies.

    .venv/bin/python analysis/paper_tables.py
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "results" / "live"
TABLES = ROOT / "paper" / "tables"
FIGURES = ROOT / "paper" / "figures"
SEED = (
    0  # every bootstrap starts from this seed, so results do not depend on call order
)

# (setting label, run, arm, policy): the live70 and long-context arms in the
# paper. In the 21 GB slow-disk setting, the 7131811-13 runs share one device
# for disk reads and writes and the others do not; the report pools them.
L70 = [
    ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7124913", "tier_lru", "LRU"),
    ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7131805", "tier_reuse", "Ours"),
    ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7131806", "tier_reuse", "Oracle"),
    ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7585195", "tier_lru", "LRU"),
    ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7585196", "tier_reuse", "Ours"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7124915", "tier_lru", "LRU"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7131811", "tier_lru", "LRU"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7131807", "tier_reuse", "Ours"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7131812", "tier_reuse", "Ours"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7131808", "tier_reuse", "Oracle"),
    ("21 GB, 0.25 GB/s disk", "live70_ts0.35_7131813", "tier_reuse", "Oracle"),
    ("12.6 GB, no disk", "live70_ts0.35_7131824", "cpu_lru", "LRU"),
    ("12.6 GB, no disk", "live70_ts0.35_7131825", "cpu_reuse", "Ours"),
    ("12.6 GB, no disk", "live70_ts0.35_7131826", "cpu_reuse", "Oracle"),
    ("21 GB, no disk", "live70_ts0.35_7131827", "cpu_lru", "LRU"),
    ("21 GB, no disk", "live70_ts0.35_7131828", "cpu_reuse", "Ours"),
    ("21 GB, no disk", "live70_ts0.35_7131829", "cpu_reuse", "Oracle"),
    ("Long contexts, 21 GB, native disk", "tl70_longctx_7131821", "tier_lru", "LRU"),
    ("Long contexts, 21 GB, native disk", "tl70_longctx_7131822", "tier_reuse", "Ours"),
    ("Long contexts, 21 GB, native disk", "tl70_longctx_7131823", "tier_reuse", "Oracle"),
]
# LRU at a 4.2 GB CPU tier with the native disk, at two loads (time scale 1.0
# and 2.0): the check that chose time scale 2.0 for live70.
LOAD_CHECK = [
    ("4.2 GB, native disk", "live70_ts0.35_7124171", "tier_lru", "LRU, time scale 1.0"),
    ("4.2 GB, native disk", "live70_ts0.35_7124172", "tier_lru", "LRU, time scale 2.0"),
]
# The earlier tool-nfh2 predictor on the 12.6 GB setting.
NFH2 = ("12.6 GB, 0.25 GB/s disk", "live70_ts0.35_7124914", "tier_reuse", "Ours (nfh2)")
# Table 3's 35-session rows: LRU and ours with the node's own disk, three runs
# each.
L35_NATIVE = [
    ("35 sessions, 4.2 GB, native disk", "live35_6971095", "tier_lru", "LRU"),
    ("35 sessions, 4.2 GB, native disk", "live35_6977830", "tier_lru", "LRU"),
    ("35 sessions, 4.2 GB, native disk", "live35_6977832", "tier_lru", "LRU"),
    ("35 sessions, 4.2 GB, native disk", "live35_6971095", "tier_reuse", "Ours"),
    ("35 sessions, 4.2 GB, native disk", "live35_6977831", "tier_reuse", "Ours"),
    ("35 sessions, 4.2 GB, native disk", "live35_6977833", "tier_reuse", "Ours"),
    ("35 sessions, 32 GB, native disk", "live35_7096516", "tier_lru", "LRU"),
    ("35 sessions, 32 GB, native disk", "live35_7096526", "tier_lru", "LRU"),
    ("35 sessions, 32 GB, native disk", "live35_7096536", "tier_lru", "LRU"),
    ("35 sessions, 32 GB, native disk", "live35_7096517", "tier_reuse", "Ours"),
    ("35 sessions, 32 GB, native disk", "live35_7096527", "tier_reuse", "Ours"),
    ("35 sessions, 32 GB, native disk", "live35_7096537", "tier_reuse", "Ours"),
]
# live35 sensitivity sweep: three repeats per (CPU tier, disk) and policy.
L35_RUNS = [f"live35_{j}" for j in range(7096516, 7096546)] + [
    "live35_6971095",
    "live35_6977830",
    "live35_6977831",
    "live35_6977832",
    "live35_6977833",
]


def load(run: str, arm: str) -> dict:
    d = LIVE / run
    a = json.loads((d / "args.json").read_text())
    rows = [r for r in csv.DictReader(open(d / arm / "requests.csv"))]
    m = json.loads((d / arm / "metrics_delta.json").read_text())["metrics"]
    turns = [r for r in rows if r["kind"] == "turn"]
    resumes, tbt, recomp = [], [], []
    prev: dict[str, int] = {}
    for r in turns:
        sid = r["session_id"]
        if r["ttft_s"] and int(r["turn"]) > 0:
            t = float(r["ttft_s"])
            resumes.append((sid, t))
            cached = int(r["cached_tokens"] or 0)
            if sid in prev and cached < prev[sid] // 16 * 16:
                recomp.append(t)
        n = int(r["output_tokens"] or 0)
        if r["ttft_s"] and r["e2e_s"] and n >= 2:
            tbt.append((sid, (float(r["e2e_s"]) - float(r["ttft_s"])) / (n - 1)))
        prev[sid] = int(r["prompt_tokens"])
    return {"args": a, "resumes": resumes, "tbt": tbt, "recomp": recomp, "m": m}


def metric(m: dict, name: str, **labels) -> float:
    return sum(
        v
        for k, v in m.items()
        if k.split("{")[0] == name and all(f'{a}="{b}"' in k for a, b in labels.items())
    )


def boot(pairs: list[tuple[str, float]], q: float, n: int = 1000) -> tuple:
    by: dict[str, list[float]] = {}
    for sid, v in pairs:
        by.setdefault(sid, []).append(v)
    groups = [np.array(v) for v in by.values()]
    rng = np.random.default_rng(SEED)
    est = float(np.quantile(np.concatenate(groups), q))
    out = []
    for _ in range(n):
        pick = rng.choice(len(groups), len(groups))
        out.append(np.quantile(np.concatenate([groups[i] for i in pick]), q))
    lo, hi = np.quantile(out, [0.025, 0.975])
    return est, float(lo), float(hi)


def vals(pairs):
    return np.array([v for _, v in pairs])


def summarize(run: str, arm: str) -> dict:
    r = load(run, arm)
    m = r["m"]
    ttft = vals(r["resumes"])
    tbt = vals(r["tbt"]) * 1000
    tbt_ms = [(s, v * 1000) for s, v in r["tbt"]]
    hits = metric(m, "vllm:kv_offload_tiering_chunk_hits_total", tier="0:primary")
    queries = metric(m, "vllm:kv_offload_tiering_chunk_queries_total", tier="0:primary")
    return {
        "n": len(ttft),
        "p50": float(np.quantile(ttft, 0.5)),
        "p90": boot(r["resumes"], 0.9),
        "p99": boot(r["resumes"], 0.99),
        "mean": float(ttft.mean()),
        "le1": float((ttft <= 1).mean()),
        "le2": float((ttft <= 2).mean()),
        "le5": float((ttft <= 5).mean()),
        "tbt_n": len(tbt),
        "tbt_mean": float(tbt.mean()),
        "tbt_p50": float(np.quantile(tbt, 0.5)),
        "tbt_p90": boot(tbt_ms, 0.9),
        "tbt_p99": boot(tbt_ms, 0.99),
        "tpot_server_ms": 1000
        * metric(m, "vllm:request_decode_time_seconds_sum")
        / max(1.0, metric(m, "vllm:generation_tokens_total")),
        "disk_gb": metric(m, "vllm:kv_offload_tiering_read_bytes_total", tier="1:fs")
        / 1e9,
        "disk_write_gb": metric(
            m, "vllm:kv_offload_tiering_write_bytes_total", tier="1:fs"
        )
        / 1e9,
        "load_gb_s": metric(m, "vllm:kv_offload_load_bytes_total")
        / 1e9
        / max(1e-9, metric(m, "vllm:kv_offload_load_time_total")),
        "external_share": metric(
            m, "vllm:prompt_tokens_by_source_total", source="external_kv_transfer"
        )
        / max(1.0, metric(m, "vllm:prompt_tokens_total")),
        "disk_wait_s": metric(m, "vllm:kv_offload_lookup_async_delay_seconds_sum"),
        "cpu_hit": hits / queries if queries else float("nan"),
        "recompute_mtok": metric(
            m, "vllm:prompt_tokens_by_source_total", source="local_compute"
        )
        / 1e6,
        "gpu_hit": metric(
            m, "vllm:prompt_tokens_by_source_total", source="local_cache_hit"
        )
        / max(1.0, metric(m, "vllm:prompt_tokens_total")),
        "prefill_s": metric(m, "vllm:request_prefill_time_seconds_sum"),
        "queue_s": metric(m, "vllm:request_queue_time_seconds_sum"),
        "queue_mean": metric(m, "vllm:request_queue_time_seconds_sum")
        / max(1.0, metric(m, "vllm:request_queue_time_seconds_count")),
        "preempt": metric(m, "vllm:num_preemptions_total"),
        "recomp_n": len(r["recomp"]),
        "recomp_p90": float(np.quantile(r["recomp"], 0.9)) if r["recomp"] else None,
        "recomp_mean": float(np.mean(r["recomp"])) if r["recomp"] else None,
        "args": r["args"],
        "_ttft": ttft,
        "_tbt": tbt,
    }


def table(path: str, header: str, rows: list[str], cols: str) -> None:
    body = "\n".join(rows)
    (TABLES / path).write_text(
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


S: dict = {}


def savefig(fig, name: str) -> None:
    # No timestamp, so regenerated PDFs are byte-identical to the committed ones.
    fig.savefig(
        FIGURES / name,
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": None,
            "Producer": None,
        },
    )


SETTINGS = [
    "12.6 GB, 0.25 GB/s disk",
    "21 GB, 0.25 GB/s disk",
    "12.6 GB, no disk",
    "21 GB, no disk",
    "Long contexts, 21 GB, native disk",
]
POLICIES = ("LRU", "Ours", "Oracle")


def arms(setting: str, pol: str) -> list[tuple[str, str]]:
    return [
        (r, a) for lbl, r, a, p in [*L70, *L35_NATIVE] if lbl == setting and p == pol
    ]


def by_session(runs: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    """Resume TTFTs per session, pooled over repeated runs of one arm."""
    out: dict[str, list[float]] = {}
    for run, arm in runs:
        for sid, t in load(run, arm)["resumes"]:
            out.setdefault(sid, []).append(t)
    return {k: np.array(v) for k, v in out.items()}


def paired_change(base: dict, other: dict, q: float = 0.9, n: int = 2000) -> tuple:
    """Percent change in a TTFT quantile against `base`, with a 95% bootstrap
    interval that resamples sessions for both policies together (every
    policy replays the same sessions)."""
    sids = sorted(set(base) & set(other))
    rng = np.random.default_rng(SEED)

    def stat(pick):
        a = np.concatenate([base[sids[i]] for i in pick])
        b = np.concatenate([other[sids[i]] for i in pick])
        return 100 * (np.quantile(b, q) / np.quantile(a, q) - 1)

    est = stat(range(len(sids)))
    draws = [stat(rng.choice(len(sids), len(sids))) for _ in range(n)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(est), float(lo), float(hi)


def avg(setting: str, pol: str, key) -> float:
    return float(np.mean([key(S[ra]) for ra in arms(setting, pol)]))


def vs_lru(pol: str, new: float, base: float) -> str:
    """Change against LRU as a LaTeX cell, '--' on LRU's own row."""
    if pol == "LRU":
        return "--"
    change = 100 * (new / base - 1)
    return f"{'$-$' if change < 0 else '$+$'}{abs(change):.0f}\\%"


def signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "$-$") if round(x) else "0"


def two_line(setting: str) -> tuple[str, str]:
    head, _, tail = setting.partition(", ")
    return head + ",", tail


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for _, run, arm, _ in [*L70, *L35_NATIVE, *LOAD_CHECK, NFH2]:
        S[(run, arm)] = summarize(run, arm)

    # Resume TTFT: p50, pooled p90, paired change in p90, share of TTFT queued.
    rows = []
    for setting in [*SETTINGS, *dict.fromkeys(e[0] for e in L35_NATIVE)]:
        if rows:
            rows.append("\\midrule")
        base = by_session(arms(setting, "LRU"))
        labels = [*two_line(setting), ""]
        pols = [p for p in POLICIES if arms(setting, p)]
        for label, pol in zip(labels, pols):
            sess = by_session(arms(setting, pol))
            ttft = np.concatenate(list(sess.values()))
            queued = avg(setting, pol, lambda s: s["queue_mean"] / s["mean"])
            if pol == "LRU":
                change = "--"
            else:
                est, lo, hi = paired_change(base, sess)
                change = f"{signed(est)}\\% \\ci{{{signed(lo)}}}{{{signed(hi)}}}"
                if lo <= 0 <= hi:
                    change = f"\\textcolor{{gray}}{{{change}}}"
            rows.append(
                f"{label} & {pol} & {np.quantile(ttft, 0.5):.2f} & "
                f"{np.quantile(ttft, 0.9):.2f} & {change} & {100 * queued:.0f}\\% \\\\"
            )
    table(
        "ttft.tex",
        "Setting & Policy & p50 (s) & p90 (s) & p90 vs.\\ LRU [95\\% CI] & Queued",
        rows,
        "llrrlr",
    )

    # Disk reads with the slow disk, and recomputation caused by eviction
    # without a disk: computed prompt tokens minus the new tokens every policy
    # computes (the computed count with a disk, where nothing is lost).
    new_tokens = avg(SETTINGS[0], "LRU", lambda s: s["recompute_mtok"])
    rows = []
    for size, disk, nodisk in (
        ("Smaller", SETTINGS[0], SETTINGS[2]),
        ("Larger", SETTINGS[1], SETTINGS[3]),
    ):
        if rows:
            rows.append("\\midrule")
        d0 = avg(disk, "LRU", lambda s: s["disk_gb"])
        r0 = avg(nodisk, "LRU", lambda s: s["recompute_mtok"]) - new_tokens
        for label, pol in zip((size, "", ""), POLICIES):
            d = avg(disk, pol, lambda s: s["disk_gb"])
            r = avg(nodisk, pol, lambda s: s["recompute_mtok"]) - new_tokens
            rows.append(
                f"{label} & {pol} & {d:.0f} & {vs_lru(pol, d, d0)} & "
                f"{r:.2f} & {vs_lru(pol, r, r0)} \\\\"
            )
    table(
        "work.tex",
        "CPU tier & Policy & Disk read (GB) & vs.\\ LRU "
        "& Recomputed (M tok) & vs.\\ LRU",
        rows,
        "llrrrr",
    )

    # Resumes that recomputed part of their context (no disk tier).
    rows = []
    for size, setting in (("Smaller", SETTINGS[2]), ("Larger", SETTINGS[3])):
        if rows:
            rows.append("\\midrule")
        n0 = avg(setting, "LRU", lambda s: s["recomp_n"])
        p0 = avg(setting, "LRU", lambda s: s["recomp_p90"])
        for label, pol in zip((size, "", ""), POLICIES):
            n = avg(setting, pol, lambda s: s["recomp_n"])
            p90 = avg(setting, pol, lambda s: s["recomp_p90"])
            rows.append(
                f"{label} & {pol} & {n:.0f} & {vs_lru(pol, n, n0)} & "
                f"{p90:.1f} & {vs_lru(pol, p90, p0)} \\\\"
            )
    table(
        "recompute_resumes.tex",
        "CPU tier & Policy & Resumes & vs.\\ LRU & p90 TTFT (s) & vs.\\ LRU",
        rows,
        "llrrrr",
    )
    live35_table()
    figures()
    dump = {
        f"{run}/{arm}": {k: v for k, v in s.items() if not k.startswith("_")}
        for (run, arm), s in S.items()
    }
    (TABLES / "summary.json").write_text(json.dumps(dump, indent=1, default=str))
    print("live70 runs: CPU->GPU load GB/s, prompt tokens from GPU cache and from "
        "CPU/disk, disk writes")
    for setting, run, arm, pol in L70:
        x = S[(run, arm)]
        print(
            f"  {run} {setting}, {pol}: {x['load_gb_s']:.1f} GB/s, "
            f"{100 * x['gpu_hit']:.1f}%, {100 * x['external_share']:.1f}%, "
            f"{x['disk_write_gb']:.0f} GB"
        )
    print(f"wrote {TABLES} and {FIGURES}")


def live35_table() -> None:
    cells: dict = {}
    for run in L35_RUNS:
        d = LIVE / run
        a = json.loads((d / "args.json").read_text())
        for arm in ("tier_lru", "tier_reuse"):
            if not (d / arm / "requests.csv").exists():
                continue
            s = summarize(run, arm)
            key = (round(a["cpu_bytes"] / 1e9, 1), a.get("disk_gb_s"))
            cells.setdefault(key, {}).setdefault(arm, []).append(s)
    rows = []
    order = [
        (4.2, None),
        (4.2, 0.5),
        (4.2, 0.25),
        (32.0, None),
        (32.0, 0.5),
        (32.0, 0.25),
    ]
    for key in order:
        if key not in cells:
            continue
        gb, disk = key
        c = cells[key]
        disk_s = "native" if disk is None else f"{disk} GB/s"

        def med(arm, f):
            return float(np.median([f(s) for s in c[arm]]))

        size = "Small" if gb < 10 else "Large"
        rows.append(
            f"{size} & {disk_s} & "
            f"{med('tier_lru', lambda s: s['p90'][0]):.2f} & "
            f"{med('tier_reuse', lambda s: s['p90'][0]):.2f} & "
            f"{med('tier_lru', lambda s: s['p99'][0]):.1f} & "
            f"{med('tier_reuse', lambda s: s['p99'][0]):.1f} \\\\"
        )
    table(
        "live35.tex",
        "CPU tier & Disk & \\multicolumn{2}{c}{p90 TTFT (s)} & "
        "\\multicolumn{2}{c}{p99 TTFT (s)} \\\\\n"
        " & & LRU & Ours & LRU & Ours",
        rows,
        "llrrrr",
    )


def figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "figure.dpi": 150})
    colors = {"LRU": "#7f7f7f", "Ours": "#1f77b4", "Oracle": "#2ca02c"}
    qs = [50, 60, 70, 75, 80, 85, 90, 93, 95, 97, 98, 99]

    # Resume TTFT by percentile, 12.6 GB with the slow disk.
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for label, run, arm, pol in L70[:3]:
        t = S[(run, arm)]["_ttft"]
        ax.plot(
            range(len(qs)),
            np.percentile(t, qs),
            "o-",
            ms=2.5,
            label=pol,
            color=colors[pol],
        )
    ax.set_yscale("log")
    ax.set_xticks(range(len(qs)), [f"p{q}" for q in qs], rotation=45)
    ax.set_ylabel("Resume TTFT (s)")
    ax.axvline(qs.index(90), ls=":", c="k", lw=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, "ttft_percentiles.pdf")
    plt.close(fig)

    # Mean resume TTFT split into queueing and everything else.
    groups = [
        e for e in L70 if e[0] in ("12.6 GB, 0.25 GB/s disk", "21 GB, 0.25 GB/s disk")
    ]
    seen, bars = set(), []
    for label, run, arm, pol in groups:
        if (label, pol) in seen:
            continue
        seen.add((label, pol))
        s = S[(run, arm)]
        bars.append((f"{pol}, {label.split(',')[0]}", s["queue_mean"], s["mean"]))
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    y = np.arange(len(bars))[::-1]
    q = [b[1] for b in bars]
    rest = [max(0.0, b[2] - b[1]) for b in bars]
    ax.barh(y, q, color="#e8743b", label="Queued")
    ax.barh(y, rest, left=q, color="#3b7de8", label="Load + prefill")
    ax.set_yticks(y, [b[0] for b in bars])
    ax.set_xlabel("Mean resume TTFT (s)")
    ax.legend(
        frameon=False,
        fontsize=6.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout()
    savefig(fig, "ttft_breakdown.pdf")
    plt.close(fig)

    # TBT CDF per policy, pooled over every live70 configuration.
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for pol in ("LRU", "Ours", "Oracle"):
        t = np.sort(
            np.concatenate(
                [
                    S[(r, a)]["_tbt"]
                    for lbl, r, a, p in L70
                    if p == pol and not lbl.startswith("Long")
                ]
            )
        )
        ax.plot(
            t,
            np.arange(1, len(t) + 1) / len(t),
            label=pol,
            color=colors[pol],
            lw=1.2,
            ls={"LRU": "-", "Ours": "--", "Oracle": ":"}[pol],
        )
    ax.set_xlim(20, 50)
    ax.set_xlabel("Time between tokens (ms)")
    ax.set_ylabel("CDF over responses")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    savefig(fig, "tbt_cdf.pdf")
    plt.close(fig)

    # Disk reads and recompute against LRU, averaged over configurations;
    # error bars span the configurations. Recompute counts only tokens
    # recomputed because of eviction: computed tokens minus the new tokens
    # every policy must compute (the computed count in the disk runs, where
    # nothing is lost).
    def mean_of(setting, pol, f):
        return np.mean(
            [f(S[(r, a)]) for lbl, r, a, p in L70 if lbl == setting and p == pol]
        )

    def reductions(settings, f):
        out = {}
        for pol in ("Ours", "Oracle"):
            out[pol] = [
                100 * (1 - mean_of(st, pol, f) / mean_of(st, "LRU", f))
                for st in settings
            ]
        return out

    base = mean_of("12.6 GB, 0.25 GB/s disk", "LRU", lambda s: s["recompute_mtok"])
    groups = {
        "Disk reads": reductions(
            [
                "12.6 GB, 0.25 GB/s disk",
                "21 GB, 0.25 GB/s disk",
                "Long contexts, 21 GB, native disk",
            ],
            lambda s: s["disk_gb"],
        ),
        "Recomputation": reductions(
            ["12.6 GB, no disk", "21 GB, no disk"],
            lambda s: s["recompute_mtok"] - base,
        ),
    }
    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    y = np.arange(len(groups))[::-1]
    for off, pol in ((0.18, "Ours"), (-0.18, "Oracle")):
        vals = [groups[g][pol] for g in groups]
        mean = np.array([np.mean(v) for v in vals])
        err = np.array([[m - min(v), max(v) - m] for m, v in zip(mean, vals)]).T
        ax.barh(
            y + off,
            mean,
            height=0.34,
            color=colors[pol],
            label=pol,
            xerr=err,
            error_kw={"lw": 0.8, "capsize": 2},
        )
        for yy, v in zip(y + off, vals):
            ax.text(
                max(v) + 2,
                yy,
                f"{min(v):.0f}--{max(v):.0f}%".replace("--", "–"),
                va="center",
                fontsize=6,
            )
    ax.set_yticks(y, list(groups))
    ax.set_xlim(0, 85)
    ax.set_xlabel("Reduction against LRU (%)")
    ax.legend(
        frameon=False,
        fontsize=6.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout()
    savefig(fig, "savings.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
