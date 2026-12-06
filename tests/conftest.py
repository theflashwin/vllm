import importlib.util

HAVE_VLLM = importlib.util.find_spec("vllm") is not None

# These tests drive the policy and the disk tier through vLLM 0.31.0, which
# installs only on Linux. Without it, the simulator and trace tests still run.
collect_ignore = [] if HAVE_VLLM else ["test_vllm_policy.py", "test_slow_disk.py"]


def pytest_report_header(config):
    if not HAVE_VLLM:
        return (
            "vLLM not installed: skipping test_vllm_policy.py and "
            "test_slow_disk.py (install requirements-gpu.txt on Linux to run them)"
        )
    return None
