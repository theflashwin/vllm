"""ReuseAwareCachePolicy driven through vLLM's real CPUOffloadingManager."""

import json
import select
import socket

import pytest
from kvplace.hints import HINT_ADDR_ENV, ReuseHint, encode_datagram

from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def keys(*ints: int):
    return [make_offload_key(str(i).encode(), 0) for i in ints]


def ctx(req_id: str, hint: ReuseHint | None) -> ReqContext:
    params = hint.to_kv_transfer_params() if hint else None
    return ReqContext(req_id=req_id, kv_transfer_params=params)


@pytest.fixture
def setup():
    manager = CPUOffloadingManager(
        num_chunks=4,
        cache_policy="ReuseAwareCachePolicy",
        cache_policy_module_path="kvplace.vllm_policy",
        store_threshold=0,
    )
    clock = FakeClock()
    manager._policy._clock = clock
    return manager, clock


@pytest.fixture
def udp_setup(monkeypatch, setup):
    """A policy bound to a free UDP port, and a `send(hint, age_s)` that
    returns once the datagram is readable."""
    monkeypatch.setenv(HINT_ADDR_ENV, "127.0.0.1:0")
    _, clock = setup
    manager = CPUOffloadingManager(
        num_chunks=4,
        cache_policy="ReuseAwareCachePolicy",
        cache_policy_module_path="kvplace.vllm_policy",
        store_threshold=0,
    )
    policy = manager._policy
    policy._clock = policy._wall = clock
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(hint: ReuseHint, age_s: float = 0.0) -> None:
        data = encode_datagram(hint, clock.t - age_s)
        client.sendto(data, policy._hint_sock.getsockname())
        assert select.select([policy._hint_sock], [], [], 5.0)[0]

    yield manager, clock, send
    client.close()
    policy._hint_sock.close()


def run_request(manager, req_ctx, ks):
    out = manager.prepare_store(ks, req_ctx)
    assert out is not None
    manager.complete_store(ks, req_ctx)
    manager.on_request_finished(req_ctx)
    return out


def test_evicts_session_with_farthest_reuse_not_lru(setup):
    """LRU would evict session a (older); a's next turn is imminent while b's
    tool runs for minutes, so b must go."""
    manager, clock = setup
    run_request(manager, ctx("a0", ReuseHint("a", 0, 1.0)), keys(1, 2))
    clock.t = 0.5
    run_request(manager, ctx("b0", ReuseHint("b", 0, 300.0)), keys(3, 4))

    out = run_request(manager, ctx("c0", ReuseHint("c", 0, 10.0)), keys(5, 6))

    assert set(out.evicted_keys) == set(keys(3, 4))
    for k in keys(1, 2):
        assert manager.lookup(k, ReqContext(req_id="x")) is LookupResult.HIT


def test_demo_log_records_lru_choice(monkeypatch, tmp_path):
    """The demo log must name both picks: ours (b, back in 300 s) and the one
    LRU would have made (a, oldest, back in 1 s)."""
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("KVPLACE_DEMO_LOG", str(log))
    manager = CPUOffloadingManager(
        num_chunks=4,
        cache_policy="ReuseAwareCachePolicy",
        cache_policy_module_path="kvplace.vllm_policy",
        store_threshold=0,
    )
    clock = FakeClock()
    manager._policy._clock = manager._policy._wall = clock
    run_request(manager, ctx("a0", ReuseHint("a", 0, 1.0, tool="Bash")), keys(1, 2))
    clock.t = 0.5
    run_request(manager, ctx("b0", ReuseHint("b", 0, 300.0)), keys(3, 4))
    run_request(manager, ctx("c0", ReuseHint("c", 0, 10.0)), keys(5, 6))
    manager._policy._demo.close()

    events = [json.loads(line) for line in log.read_text().splitlines()]
    hints = [e for e in events if e["ev"] == "hint"]
    assert (hints[0]["session"], hints[0]["tool"]) == ("a", "Bash")
    (evict,) = [e for e in events if e["ev"] == "evict"]
    assert evict["ours"] == [
        {"session": "b", "idle_s": 0.0, "back_in_s": 300.0, "chunks": 2}
    ]
    assert evict["lru"]["session"] == "a"
    assert evict["lru"]["back_in_s"] == pytest.approx(0.5)


def test_final_session_evicted_first(setup):
    """The finished session is the most recent, so LRU would keep it."""
    manager, clock = setup
    run_request(manager, ctx("b0", ReuseHint("b", 0, 300.0)), keys(3, 4))
    run_request(manager, ctx("a0", ReuseHint("a", 0, final=True)), keys(1, 2))

    out = run_request(manager, ctx("c0", ReuseHint("c", 0, 10.0)), keys(5))

    assert out.evicted_keys == keys(2)  # tail of the finished session first


def test_shared_prefix_kept(setup):
    """Chunk 1 is used by two sessions and is the LRU victim; keep it."""
    manager, clock = setup
    run_request(manager, ctx("a0", ReuseHint("a", 0, 100.0)), keys(1, 2))
    run_request(manager, ctx("b0", ReuseHint("b", 0, 100.0)), keys(1, 3))
    manager.touch(keys(2, 3), ReqContext(req_id="t"))
    run_request(manager, ctx("c0", None), keys(4))

    out = run_request(manager, ctx("d0", None), keys(5))

    assert len(out.evicted_keys) == 1
    assert out.evicted_keys[0] in keys(2, 3)


def test_unhinted_requests_fall_back_to_lru(setup):
    manager, clock = setup
    run_request(manager, ctx("r0", None), keys(1, 2))
    run_request(manager, ctx("r1", None), keys(3, 4))

    out = run_request(manager, ctx("r2", None), keys(5, 6))

    assert set(out.evicted_keys) == set(keys(1, 2))


def test_unowned_chunks_age(setup):
    """Unowned chunks stored long ago must not outlast a slightly late session."""
    manager, clock = setup
    run_request(manager, ctx("r0", None), keys(1, 2))
    clock.t = 50.0
    run_request(manager, ctx("a0", ReuseHint("a", 0, 1.0)), keys(3, 4))
    clock.t = 100.0

    out = run_request(manager, ctx("r1", None), keys(5))

    assert out.evicted_keys == keys(2)  # tail first, as for sessions


def test_hint_only_request_updates_deadline(setup):
    """A post-response hint evicts original blocks, not only its padding block."""
    manager, clock = setup
    run_request(manager, ctx("a0", ReuseHint("a", 0)), keys(1, 2))
    run_request(manager, ctx("b0", ReuseHint("b", 0, 300.0)), keys(3))
    run_request(manager, ctx("a0-hint", ReuseHint("a", 0, final=True)), keys(4))

    # Keep the padding block in the request so it cannot satisfy eviction.
    out = run_request(manager, ctx("c0", None), keys(4, 5))

    assert out.evicted_keys[0] in keys(1, 2)
    assert manager.lookup(keys(3)[0], ReqContext(req_id="x")) is LookupResult.HIT


def test_late_hint_does_not_replace_a_newer_turn(setup):
    """A delayed hint for turn 0 must not extend turn 1's reuse deadline."""
    manager, _ = setup
    run_request(manager, ctx("a0", ReuseHint("a", 0)), keys(1))
    run_request(manager, ctx("a1", ReuseHint("a", 1, 5.0)), keys(2))
    run_request(manager, ctx("b0", ReuseHint("b", 0, 100.0)), keys(3))
    run_request(manager, ctx("a0-hint", ReuseHint("a", 0, 300.0)), keys(4))

    out = run_request(manager, ctx("c0", None), keys(5))

    assert out.evicted_keys == keys(3)


def test_storeless_request_hint_needs_on_new_request(setup):
    """Documents why replay pads hint-only requests: without a store or load,
    the CPU tier only finalizes requests it saw in on_new_request, which the
    tiering manager does not forward to the primary tier."""
    manager, clock = setup
    policy = manager._policy
    hint_ctx = ctx("h", ReuseHint("a", 0, 5.0))
    manager.on_request_finished(hint_ctx)
    assert policy.hints_received == 0

    hint_ctx = ctx("h2", ReuseHint("a", 0, 5.0))
    manager.on_new_request(hint_ctx)  # CPU-only spec does call this
    manager.on_request_finished(hint_ctx)
    assert policy.hints_received == 1


def test_udp_hint_updates_deadline_without_a_request(udp_setup):
    """A datagram replaces the hint-only request: no store, no padding block."""
    manager, _, send = udp_setup
    run_request(manager, ctx("a0", ReuseHint("a", 0)), keys(1, 2))
    run_request(manager, ctx("b0", ReuseHint("b", 0, 300.0)), keys(3))
    send(ReuseHint("a", 0, final=True))

    out = run_request(manager, ctx("c0", None), keys(4, 5))

    assert out.evicted_keys[0] in keys(1, 2)
    assert manager.lookup(keys(3)[0], ReqContext(req_id="x")) is LookupResult.HIT


def test_udp_hint_survives_its_turn_finishing_late(udp_setup):
    """The engine can report a turn finished after its datagram arrived; the
    turn's estimate-free hint must not clear the estimate."""
    manager, _, send = udp_setup
    a0 = ctx("a0", ReuseHint("a", 0))
    assert manager.prepare_store(keys(1, 2), a0) is not None
    manager.complete_store(keys(1, 2), a0)
    run_request(manager, ctx("b0", ReuseHint("b", 0, 100.0)), keys(3))
    send(ReuseHint("a", 0, 300.0))
    manager.on_request_finished(a0)

    out = run_request(manager, ctx("c0", None), keys(4, 5))

    assert out.evicted_keys[0] in keys(1, 2)


def test_udp_hint_deadline_counts_from_send_time(udp_setup):
    """The policy reads datagrams on its next call, which can be much later."""
    manager, clock, send = udp_setup
    clock.t = 100.0
    run_request(manager, ctx("a0", ReuseHint("a", 0)), keys(1, 2))
    run_request(manager, ctx("b0", ReuseHint("b", 0, 50.0)), keys(3))
    send(ReuseHint("a", 0, 60.0), age_s=20.0)

    out = run_request(manager, ctx("c0", None), keys(4, 5))

    assert out.evicted_keys == keys(3)
