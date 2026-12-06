import importlib.util

# These tests drive the policy and the disk tier through vLLM 0.31.0, which
# installs only on Linux. Without it, the simulator and trace tests still run.
collect_ignore = (
    []
    if importlib.util.find_spec("vllm")
    else ["test_vllm_policy.py", "test_slow_disk.py"]
)
