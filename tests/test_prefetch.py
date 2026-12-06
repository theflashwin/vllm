"""Budgeted prefetch from the disk tier (kvplace.prefetch_experiment)."""

from kvplace.prefetch_experiment import PrefetchConfig, PrefetchExperiment
from kvplace.sim import CostModel
from kvplace.trace import Session, Turn


def prefetch_trace():
    return [
        Session(str(i), i * 4.0, [Turn(256, 0, "grep", 1.0), Turn(16, 0)])
        for i in range(12)
    ]


def test_prefetch_budgets_bound_resident_and_inflight_blocks():
    """Transferred bytes must be accounted for, including discarded completions."""
    config = PrefetchConfig(chunk_blocks=4, capacity_fraction=0.5)
    sim = PrefetchExperiment(prefetch_trace(), "budget", CostModel(), 0, 8, config)
    result = sim.run()
    c = result.counters

    assert c.sec_to_cpu_prefetch_blocks > 0
    assert sim.metrics["peak_prefetch_blocks"] <= 4
    assert (
        c.prefetch_used_blocks + c.prefetch_wasted_blocks
        == c.sec_to_cpu_prefetch_blocks
    )
    assert c.hint_requests == 24
    end = max(r.arrival_s + r.ttft_s for r in result.records)
    rate = config.bandwidth_fraction * sim.cost.sec_cpu_gbps * 1e9
    assert c.sec_to_cpu_prefetch_blocks * sim.cost.block_bytes <= (
        config.chunk_blocks * sim.cost.block_bytes + rate * end
    )


def test_uncertainty_gate_rejects_calls_outside_residency_window():
    """A median estimate alone must not bypass the probability gate."""
    config = PrefetchConfig(
        chunk_blocks=4, capacity_fraction=0.5, residency_window_s=0.001
    )
    sim = PrefetchExperiment(prefetch_trace(), "uncertain", CostModel(), 0, 8, config)
    result = sim.run()

    assert sim.metrics["prefetch_rejected_uncertain"] > 0
    assert sim.metrics["prefetch_rejected_cold"] > 0
    assert result.counters.sec_to_cpu_prefetch_blocks == 0


def test_prefetch_completion_after_resume_is_wasted_and_demand_waits():
    """In-flight reads occupy bandwidth without prematurely populating CPU."""
    sessions = prefetch_trace()
    cost = CostModel(sec_cpu_gbps=0.01)
    sim = PrefetchExperiment(sessions, "fixed", cost, 0, 8, PrefetchConfig())
    result = sim.run()

    assert sim.metrics["prefetch_stale_blocks"] > 0
    assert sim.metrics["demand_link_wait_s"] > 0
    c = result.counters
    assert (
        c.prefetch_used_blocks + c.prefetch_wasted_blocks
        == c.sec_to_cpu_prefetch_blocks
    )


