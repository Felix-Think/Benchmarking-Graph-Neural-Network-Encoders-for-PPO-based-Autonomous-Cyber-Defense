"""CPU policy-call latency on fixed initial observations, not simulator speed."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

import torch
from torch_geometric import get_home_dir, set_home_dir

from acd_benchmark.cyber.benchmark_env import make_benchmark_env
from acd_benchmark.rl.policies.factory import build_policy


def benchmark_cpu_policy(run_dir, repeats=100, warmup=10):
    if repeats <= 0 or warmup < 0:
        raise ValueError("Positive repeats and nonnegative warmup required")
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    checkpoint_path = run_dir / "checkpoint.pt"
    torch.set_num_threads(1)
    old_cache = get_home_dir()
    with tempfile.TemporaryDirectory(prefix="acd-latency-pyg-") as cache:
        set_home_dir(cache)
        try:
            policy = build_policy(config).cpu().eval()
        finally:
            set_home_dir(old_cache)
    # Checkpoints are trusted artifacts created by this training pipeline.
    saved = torch.load(checkpoint_path, map_location="cpu")
    policy.load_state_dict(saved["policy_state_dict"], strict=True)
    env = make_benchmark_env(config, seed=10000)
    observations, infos = env.reset(seed=10000)
    inputs = [
        (
            torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(infos[agent]["action_mask"], dtype=torch.bool).unsqueeze(0),
        )
        for agent, observation in observations.items()
    ]
    digest = hashlib.sha256()
    for observation, mask in inputs:
        digest.update(observation.numpy().tobytes())
        digest.update(mask.numpy().tobytes())
    durations = []
    with torch.no_grad():
        for index in range(warmup + repeats):
            observation, mask = inputs[index % len(inputs)]
            started = perf_counter()
            policy.get_action_and_value(observation, action_mask=mask)
            elapsed = perf_counter() - started
            if index >= warmup:
                durations.append(1000 * elapsed)
    return {
        "encoder": config["encoder"],
        "seed": config["seed"],
        "device": "cpu",
        "torch_threads": 1,
        "batch_size": 1,
        "timed_calls": repeats,
        "warmup_calls": warmup,
        "input_scope": "five_initial_blue_observations_round_robin_q1_no_extra_mask",
        "method": "get_action_and_value_including_mask_sampling_and_critic_no_grad",
        "input_sha256": digest.hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "parameter_count": sum(parameter.numel() for parameter in policy.parameters()),
        "latency_ms_mean": statistics.mean(durations),
        "latency_ms_median": statistics.median(durations),
        "latency_ms_p95_nearest_rank": sorted(durations)[math.ceil(0.95 * repeats) - 1],
        "latency_ms_sample_std": statistics.stdev(durations) if repeats > 1 else None,
        "policy_calls_per_second": 1000 * repeats / sum(durations),
        "scope_note": "Standalone CPU policy calls after training; not rollout latency, GPU latency or a varied-state workload.",
        "run_directory": str(run_dir),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = benchmark_cpu_policy(args.run_dir, repeats=args.repeats)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
