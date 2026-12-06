"""Build a short demo trace, and play back a recorded live run as a readable feed.

A demo run is an ordinary live replay with DEMO=1 (scripts/run_baselines.sh):
the policy logs every hint and eviction, with the session LRU would have
evicted in the same call, and the client logs every turn. `view` merges the two
logs and prints them at a chosen speed, for screen recording.

    python -m kvplace.demo trace traces/live/live70_ts0.35.jsonl \\
        traces/live/demo12.jsonl --sessions 12 --start-scale 0.15
    python -m kvplace.demo view results/live/<run>/tier_reuse --speed 8
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from kvplace.trace import read_trace, write_trace

CHUNK_MIB = 2.0  # 16 tokens of Llama 3.1 8B KV (128 KiB per token)


def make_trace(src: str, dst: str, sessions: int, start_scale: float) -> None:
    picked = sorted(read_trace(src), key=lambda s: s.start_s)[:sessions]
    write_trace([replace(s, start_s=s.start_s * start_scale) for s in picked], dst)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt_s(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


class Feed:
    def __init__(self, events: list[dict], args) -> None:
        self.events = sorted(events, key=lambda e: e["t"])
        self.args = args
        self.t0 = min(
            (e["t"] for e in self.events if e["ev"] == "turn"),
            default=self.events[0]["t"] if self.events else 0.0,
        )
        self.labels: dict[str, str] = {}
        self.doing: dict[str, str] = {}
        # Since each session's last turn: when LRU picked it and ours did not,
        # and when ours evicted from it.
        self.lru_pick: dict[str, float] = {}
        self.ours_pick: dict[str, float] = {}
        self.windows = self.disagree = 0
        self.kept: list[float] = []
        self.missed: list[float] = []
        color = args.color and sys.stdout.isatty() or args.color == "always"
        self.c = {
            k: (v if color else "")
            for k, v in {
                "dim": "\033[2m",
                "bold": "\033[1m",
                "red": "\033[31m",
                "green": "\033[32m",
                "yellow": "\033[33m",
                "blue": "\033[34m",
                "off": "\033[0m",
            }.items()
        }

    def label(self, sid: str) -> str:
        if sid in ("shared", "unowned"):
            return {"shared": "shared prefix", "unowned": "unhinted blocks"}[sid]
        if sid not in self.labels:
            self.labels[sid] = f"S{len(self.labels) + 1:02d}"
        return self.labels[sid]

    def clock(self, t: float) -> str:
        m, s = divmod(max(0, int(t - self.t0)), 60)
        return f"{m:02d}:{s:02d}"

    def describe(self, d: dict) -> str:
        sid = d["session"]
        name = self.label(sid)
        if sid in ("shared", "unowned"):
            return name
        if d.get("final"):
            return f"{name} (session ended)"
        parts = [self.doing[sid]] if sid in self.doing else []
        if (b := d.get("back_in_s")) is not None:
            parts.append(f"back in ~{fmt_s(b)}" if b >= 0 else f"{fmt_s(-b)} late")
        elif (idle := d.get("idle_s")) is not None:
            parts.append(f"idle {fmt_s(idle)}")
        return f"{name} ({', '.join(parts)})" if parts else name

    def hint(self, e: dict) -> str | None:
        sid, tool = e["session"], e.get("tool")
        self.doing[sid] = {
            "human": "waiting on the user",
            "none": "thinking",
            None: "thinking",
        }.get(tool, f"running {tool}")
        if e.get("final"):
            return f"{self.label(sid)} finished: its KV can go first"
        back = e.get("back_in_s")
        if back is None or (back < self.args.min_wait and not self.args.all):
            return None
        line = f"{self.label(sid)} {self.doing[sid]} → predicted back in {fmt_s(back)}"
        if e.get("actual_s") is not None:
            line += f"{self.c['dim']} (actual {fmt_s(e['actual_s'])}){self.c['off']}"
        return line

    def evict(self, group: list[dict]) -> list[str]:
        self.windows += 1
        mib = sum(e["n"] for e in group) * self.args.chunk_mib
        ours: dict[str, dict] = {}
        for e in group:
            for d in e["ours"]:
                prev = ours.get(d["session"])
                ours[d["session"]] = {
                    **d,
                    "chunks": d["chunks"] + (prev["chunks"] if prev else 0),
                }
        lru = group[0].get("lru")
        t = group[0]["t"]
        for sid in ours:
            self.ours_pick.setdefault(sid, t)
        head = f"CPU memory full → move {mib:.0f} MiB out to disk"
        ours_s = ", ".join(self.describe(d) for d in ours.values())
        if lru is None or lru["session"] in ours:
            if not self.args.all:
                return []
            return [f"{self.c['dim']}{head}: {ours_s} (LRU agrees){self.c['off']}"]
        self.disagree += 1
        if lru["session"] not in ("shared", "unowned"):
            self.lru_pick.setdefault(lru["session"], t)
        return [
            head,
            f"       {self.c['green']}ours evicts{self.c['off']} {ours_s}",
            f"       {self.c['red']}LRU would evict{self.c['off']} "
            f"{self.describe(lru)}",
        ]

    def turn(self, e: dict) -> str | None:
        sid, k = e["session"], e["turn"]
        if k == 0:
            self.label(sid)
            return f"{self.c['blue']}{self.label(sid)} starts{self.c['off']}"
        lru_t = self.lru_pick.pop(sid, None)
        ours_t = self.ours_pick.pop(sid, None)
        wait = e.get("wait_s") or 0.0
        ttft = e.get("ttft_s")
        line = f"{self.label(sid)} back after {fmt_s(wait)}"
        if ttft is not None:
            line += f" → first token in {ttft:.2f} s"
        if ours_t is not None:
            self.missed.append(wait)
            return (
                f"{line}  {self.c['yellow']}(ours evicted part of it at "
                f"{self.clock(ours_t)}){self.c['off']}"
            )
        if lru_t is not None:
            self.kept.append(wait)
            return (
                f"{line}  {self.c['green']}LRU would have evicted it at "
                f"{self.clock(lru_t)}; ours kept it in CPU memory{self.c['off']}"
            )
        if wait < self.args.min_wait and not self.args.all:
            return None
        return line

    def lines(self):
        """(time, text) pairs in order; evictions within a window coalesce."""
        group: list[dict] = []
        for e in self.events:
            if group and (
                e["ev"] != "evict" or e["t"] - group[0]["t"] > self.args.window
            ):
                for text in self.evict(group):
                    yield group[0]["t"], text
                group = []
            if e["ev"] == "evict":
                group.append(e)
                continue
            text = self.hint(e) if e["ev"] == "hint_sent" else self.turn(e)
            if text:
                yield e["t"], text
        for text in self.evict(group) if group else []:
            yield group[0]["t"], text


def header(arm: Path, speed: float) -> list[str]:
    node = arm.parent / "node.txt"
    keep = ("host:", "gpu:", "model:", "configs:", "gpu_blocks:", "disk tier")
    out = []
    if node.exists():
        out = [
            ln.strip() for ln in node.read_text().splitlines() if ln.startswith(keep)
        ]
    return [*out, f"playback {speed:g}x real time", ""]


def view(args) -> None:
    arm = Path(args.arm)
    policy = load(arm / "policy_events.jsonl")
    client = load(arm / "client_events.jsonl")
    if not client:
        sys.exit(f"no client_events.jsonl in {arm}; was the run made with DEMO=1?")
    # The client's copy of each hint carries the tool and the true wait; the
    # policy's copy shows the server received it.
    received = {(e["session"], e["turn"]) for e in policy if e["ev"] == "hint"}
    sent = [e for e in client if e["ev"] == "hint_sent"]
    feed = Feed([*client, *(e for e in policy if e["ev"] == "evict")], args)

    for line in header(arm, args.speed):
        print(line)
    last = None
    for t, text in feed.lines():
        if args.until_s and t - feed.t0 > args.until_s:
            break
        if last is not None and args.speed > 0:
            time.sleep(min((t - last) / args.speed, args.max_pause))
        last = t
        print(f"{feed.c['dim']}{feed.clock(t)}{feed.c['off']}  {text}", flush=True)

    c = feed.c
    # The policy logs only hints with a prediction or a final flag; the tool
    # predictor makes none until it has seen a tool a few times.
    predicted = [e for e in sent if e.get("back_in_s") is not None or e.get("final")]
    hinted = sum((e["session"], e["turn"]) in received for e in predicted)
    print()
    print(f"{c['bold']}Summary{c['off']}")
    print(
        f"  hints sent by the agent client: {len(sent)}, with a prediction: "
        f"{len(predicted)}, of which read by the policy: {hinted}"
    )
    print(f"  evictions where ours and LRU disagree: {feed.disagree} of {feed.windows}")
    if feed.kept:
        med = sorted(feed.kept)[len(feed.kept) // 2]
        print(
            f"  sessions LRU would have evicted that came back, kept by ours: "
            f"{len(feed.kept)} (median wait {fmt_s(med)})"
        )
    if feed.missed:
        print(f"  sessions ours evicted from that came back: {len(feed.missed)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace", help="the first sessions of a trace, starts compressed")
    t.add_argument("src")
    t.add_argument("dst")
    t.add_argument("--sessions", type=int, default=12)
    t.add_argument("--start-scale", type=float, default=0.15)
    v = sub.add_parser("view", help="play back a DEMO=1 run")
    v.add_argument("arm", help="results/live/<run>/<config> directory")
    v.add_argument("--speed", type=float, default=8.0, help="0: print at once")
    v.add_argument("--max-pause", type=float, default=1.5, help="longest sleep (s)")
    v.add_argument("--min-wait", type=float, default=20.0, help="hide shorter waits")
    v.add_argument("--window", type=float, default=2.0, help="coalesce evictions (s)")
    v.add_argument("--until-s", type=float, help="stop at this run time")
    v.add_argument("--chunk-mib", type=float, default=CHUNK_MIB)
    v.add_argument("--all", action="store_true", help="also show routine events")
    v.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    args = p.parse_args()
    if args.cmd == "trace":
        make_trace(args.src, args.dst, args.sessions, args.start_scale)
    else:
        args.color = None if args.color == "never" else args.color
        view(args)


if __name__ == "__main__":
    main()
