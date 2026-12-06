"""Replay an agentic trace against a running vLLM OpenAI server.

Each session runs as a coroutine: send turn k, stream the response, sleep for
the tool duration, send turn k+1. Prompts are token-ID lists so consecutive
turns share an exact prefix (no chat-template or tokenizer drift). Turn k+1's
prompt contains synthetic stand-ins for turn k's output, so those tokens are
recomputed — the simulator models them the same way.

With a post-response predictor (e.g. `tool-nfhc`), each turn's request carries
its session identity without a reuse estimate. The estimate follows right
after the response, once the agent knows its tool: as a UDP datagram to the
policy with `--hint-addr`, otherwise as a hint-only request (same prefix + one
padding block, max_tokens=1), which costs the engine a request per turn.

Writes one CSV row per request plus a JSON delta of the server's Prometheus
counters (offload bytes/time, prefix-cache hits) over the run.

Example:
    python -m kvplace.replay trace.jsonl --url http://localhost:8000 \
        --predictor oracle --out results/cpu_lru

"""

import argparse
import asyncio
import csv
import json
import random
import re
import socket
import time
import zlib
from dataclasses import replace
from pathlib import Path

import aiohttp

from kvplace.hints import ReuseHint, encode_datagram, parse_addr
from kvplace.predictors import get_predictor, is_post_response
from kvplace.sim import chain_position
from kvplace.trace import Session, read_trace

VOCAB_RANGE = (1000, 20000)  # avoid special tokens in common tokenizers
METRIC_RE = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})? ([0-9.eE+-]+)$")
METRIC_PREFIXES = (
    "vllm:kv_offload",
    "vllm:prefix_cache",
    "vllm:external_prefix_cache",
    "vllm:prompt_tokens",
    "vllm:generation_tokens",
    "vllm:request_queue_time_seconds",
    "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds",
    "vllm:num_preemptions",
)


def session_tokens(session: Session, shared: list[int]) -> list[int]:
    total = session.prompt_lengths()[-1]
    rng = random.Random(session.seed)
    private = [rng.randrange(*VOCAB_RANGE) for _ in range(total)]
    n_shared = min(session.shared_prefix_tokens, total)
    return shared[:n_shared] + private[n_shared:]


async def scrape_metrics(http: aiohttp.ClientSession, url: str) -> dict[str, float]:
    async with http.get(f"{url}/metrics") as r:
        text = await r.text()
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = METRIC_RE.match(line)
        if m and m.group(1).startswith(METRIC_PREFIXES):
            key = m.group(1) + (m.group(2) or "")
            out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


def scale_hint(hint: ReuseHint | None, time_scale: float) -> ReuseHint | None:
    if hint is None or hint.expected_reuse_s is None:
        return hint
    ts = time_scale
    residual = hint.residual and tuple((e * ts, r * ts) for e, r in hint.residual)
    return replace(hint, expected_reuse_s=hint.expected_reuse_s * ts, residual=residual)


def hint_padding(session_id: str, k: int, prompt_len: int, block: int) -> list[int]:
    """Fresh tokens that complete exactly one new offload block after the
    prompt. Storing that block is what delivers the hint: in tiered mode the
    CPU tier only tracks requests that store or load a chunk, and the
    hint-only request's prefix is usually all GPU hits."""
    rng = random.Random(zlib.crc32(f"{session_id}:{k}:pad".encode()))
    n = block - prompt_len % block
    return [rng.randrange(*VOCAB_RANGE) for _ in range(n)]


async def send_hint_request(http, args, model, prompt, hint, row) -> None:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "kv_transfer_params": hint.to_kv_transfer_params(),
    }
    sent = time.time()
    async with http.post(f"{args.url}/v1/completions", json=body) as r:
        r.raise_for_status()
        await r.read()
    row["e2e_s"] = time.time() - sent


def hint_sender(addr: str | None):
    """Send a post-response hint to the policy's UDP address. Nothing listens
    under a stock policy, and the datagram is dropped."""
    if not addr:
        return None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = parse_addr(addr)

    def send(hint: ReuseHint) -> None:
        sock.sendto(encode_datagram(hint, time.time()), target)

    return send


async def run_session(
    http, args, model, session, shared, predictor, t0, rows, send_hint=None, log=None
):
    await asyncio.sleep(max(0.0, t0 + session.start_s * args.time_scale - time.time()))
    tokens = session_tokens(session, shared)
    lengths = session.prompt_lengths()
    post = is_post_response(predictor)
    hint_tasks = []
    gaps: list[float] = []  # trace time; predictors never see time_scale
    for k, turn in enumerate(session.turns):
        hint = ReuseHint(session.session_id, k) if post else predictor(session, k, gaps)
        hint = scale_hint(hint, args.time_scale)
        body = {
            "model": model,
            "prompt": tokens[: lengths[k]],
            "max_tokens": turn.output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if hint is not None:
            body["kv_transfer_params"] = hint.to_kv_transfer_params()
        if args.chain_priority:
            body["priority"] = chain_position(session, k)
        if args.session_priority:
            body["priority"] = k
        sent = time.time()
        ttft = None
        usage = {}
        async with http.post(f"{args.url}/v1/completions", json=body) as r:
            r.raise_for_status()
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if ttft is None and chunk.get("choices"):
                    ttft = time.time() - sent
                if chunk.get("usage"):
                    usage = chunk["usage"]
        done = time.time()
        details = usage.get("prompt_tokens_details") or {}
        row = {
            "kind": "turn",
            "session_id": session.session_id,
            "turn": k,
            "sent_s": sent - t0,
            "ttft_s": ttft,
            "e2e_s": done - sent,
            "prompt_tokens": lengths[k],
            "cached_tokens": details.get("cached_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "gap_before_s": gaps[-1] * args.time_scale if gaps else 0.0,
            "hint_reuse_s": hint.expected_reuse_s if hint else None,
            "hint_final": hint.final if hint else None,
        }
        rows.append(row)
        if log is not None:
            log(
                {
                    "ev": "turn",
                    "t": sent,
                    "session": session.session_id,
                    "turn": k,
                    "ttft_s": ttft,
                    "wait_s": row["gap_before_s"],
                    "prompt_tokens": lengths[k],
                    "cached_tokens": row["cached_tokens"],
                }
            )

        if post:
            # The agent now knows its tool call (or that it is done).
            post_hint = scale_hint(predictor(session, k, gaps), args.time_scale)
            if post_hint is not None and log is not None:
                last = k + 1 == len(session.turns)
                log(
                    {
                        "ev": "hint_sent",
                        "t": time.time(),
                        "session": session.session_id,
                        "turn": k,
                        "tool": turn.tool_name,
                        "back_in_s": post_hint.expected_reuse_s,
                        "final": post_hint.final,
                        "actual_s": None
                        if last
                        else turn.tool_duration_s * args.time_scale,
                    }
                )
            if post_hint is not None and send_hint is not None:
                send_hint(post_hint)
                rows.append(
                    {
                        **row,
                        "kind": "hint_udp",
                        "sent_s": time.time() - t0,
                        "ttft_s": None,
                        "e2e_s": None,
                        "cached_tokens": None,
                        "output_tokens": None,
                        "hint_reuse_s": post_hint.expected_reuse_s,
                        "hint_final": post_hint.final,
                    }
                )
            elif post_hint is not None:
                prompt = tokens[: lengths[k]] + hint_padding(
                    session.session_id, k, lengths[k], args.block_size
                )
                hint_row = {
                    **row,
                    "kind": "hint",
                    "sent_s": time.time() - t0,
                    "ttft_s": None,
                    "prompt_tokens": len(prompt),
                    "cached_tokens": None,
                    "output_tokens": 1,
                    "hint_reuse_s": post_hint.expected_reuse_s,
                    "hint_final": post_hint.final,
                }
                rows.append(hint_row)
                # Runs concurrently with the tool; never delays the next turn.
                hint_tasks.append(
                    asyncio.create_task(
                        send_hint_request(
                            http, args, model, prompt, post_hint, hint_row
                        )
                    )
                )

        if k + 1 < len(session.turns):
            await asyncio.sleep(turn.tool_duration_s * args.time_scale)
            gaps.append(turn.tool_duration_s)
            if hasattr(predictor, "observe"):
                predictor.observe(turn.tool_name, turn.tool_duration_s)
    await asyncio.gather(*hint_tasks)


async def main_async(args) -> None:
    sessions = read_trace(args.trace)
    if args.max_sessions:
        sessions = sessions[: args.max_sessions]
    predictor = get_predictor(args.predictor)
    rng = random.Random(0)
    max_shared = max(s.shared_prefix_tokens for s in sessions)
    shared = [rng.randrange(*VOCAB_RANGE) for _ in range(max_shared)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=None)
    # One connection per request: vLLM closes idle keep-alive connections after
    # 5 s, and reusing one it just closed fails with ServerDisconnectedError.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as http:
        async with http.get(f"{args.url}/v1/models") as r:
            model = args.model or (await r.json())["data"][0]["id"]
        before = await scrape_metrics(http, args.url)
        rows: list[dict] = []
        send_hint = hint_sender(args.hint_addr)
        log = None
        if args.events:
            events = open(args.events, "a", buffering=1)  # noqa: SIM115

            def log(event: dict) -> None:
                events.write(json.dumps(event) + "\n")

        t0 = time.time()
        tasks = [
            asyncio.create_task(
                run_session(
                    http, args, model, s, shared, predictor, t0, rows, send_hint, log
                )
            )
            for s in sessions
        ]
        done, pending = await asyncio.wait(tasks, timeout=args.deadline_s)
        for task in done:
            task.result()
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if pending:
            print(f"deadline: stopped {len(pending)} of {len(tasks)} sessions")
        wall = time.time() - t0
        after = await scrape_metrics(http, args.url)

    rows.sort(key=lambda r: r["sent_s"])
    with open(out / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    delta = {k: after[k] - before.get(k, 0.0) for k in after}
    with open(out / "metrics_delta.json", "w") as f:
        json.dump({"wall_s": wall, "args": vars(args), "metrics": delta}, f, indent=1)
    resume = sorted(
        r["ttft_s"]
        for r in rows
        if r["kind"] == "turn" and r["turn"] > 0 and r["ttft_s"]
    )
    if resume:
        p = lambda q: resume[int(q * (len(resume) - 1))]  # noqa: E731
        udp = sum(r["kind"] == "hint_udp" for r in rows)
        print(
            f"{len(rows) - udp} requests in {wall:.0f}s; resume TTFT "
            f"p50={p(0.5):.3f} p90={p(0.9):.3f} p99={p(0.99):.3f}"
        )
        if udp:
            print(f"{udp} hints sent by UDP")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("trace")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", help="defaults to the server's first model")
    p.add_argument("--predictor", default="none")
    p.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="multiply session start times and tool durations",
    )
    p.add_argument("--max-sessions", type=int)
    p.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="offload block_size (tokens); hint-only requests pad to it",
    )
    p.add_argument(
        "--hint-addr",
        help="host:port the policy binds (KVPLACE_HINT_ADDR); send post-response "
        "hints there by UDP instead of as hint-only requests",
    )
    p.add_argument(
        "--chain-priority",
        action="store_true",
        help="set each request's priority to the turns since the last human message",
    )
    p.add_argument(
        "--session-priority",
        action="store_true",
        help="set each request's priority to the turns since the session began",
    )
    p.add_argument("--deadline-s", type=float, help="stop and save rows after this")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument(
        "--events", help="append a JSON line per turn and hint here (kvplace.demo)"
    )
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
