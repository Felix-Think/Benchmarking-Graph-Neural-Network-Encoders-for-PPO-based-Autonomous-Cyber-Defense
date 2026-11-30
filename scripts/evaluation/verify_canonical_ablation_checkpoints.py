"""Check trained checkpoint shapes and A0/NodeMLP invariants before a long run."""

import argparse
import json
from pathlib import Path
import time

from scripts.evaluation.run_canonical_ablations import sha256, write_json


def main(argv=None):
    import numpy as np
    import torch
    from acd_benchmark.cyber.benchmark_env import make_benchmark_env
    from acd_benchmark.cyber.canonical_dynamic_ablation import CanonicalDynamicAblation
    from acd_benchmark.rl.policies.encoder_ablation import encoder_propagation
    from acd_benchmark.rl.policies.factory import build_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Prepared ablation run root")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    torch.set_num_threads(1)
    seen = set()
    records = []
    started = time.perf_counter()
    snapshot = None
    for job in manifest["jobs"]:
        path = Path(job["checkpoint"])
        if path in seen:
            continue
        seen.add(path)
        config = json.loads(Path(job["config"]).read_text())
        if snapshot is None:
            seed = manifest["protocol"]["environment_seed"]
            base_env = make_benchmark_env(config, seed=seed)
            raw, infos = base_env.reset(seed=seed)
            identity = CanonicalDynamicAblation(make_benchmark_env(config, seed=seed))
            wrapped, wrapped_info = identity.reset(seed=seed)
            for agent in base_env.possible_agents:
                np.testing.assert_array_equal(raw[agent], wrapped[agent])
                np.testing.assert_array_equal(infos[agent]["action_mask"], wrapped_info[agent]["action_mask"])
            snapshot = torch.from_numpy(np.stack([raw[a] for a in base_env.possible_agents]))
        if sha256(path) != job["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        assert checkpoint["total_simulator_steps"] == manifest["protocol"]["expected_training_ticks"]
        policy = build_policy(config).cpu().eval()
        policy.load_state_dict(checkpoint["policy_state_dict"])
        del checkpoint
        weights = {k: v.clone() for k, v in policy.state_dict().items()}
        with torch.no_grad():
            before = policy(snapshot)
            with encoder_propagation(policy, no_neighbors=False):
                identity_output = policy(snapshot)
            with encoder_propagation(policy, no_neighbors=True):
                no_neighbors = policy(snapshot)
            after = policy(snapshot)
        for expected, actual, restored in zip(before, identity_output, after):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            torch.testing.assert_close(expected, restored, rtol=0, atol=0)
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
        if job["encoder"] == "nodemlp":
            for expected, actual in zip(before, no_neighbors):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        assert before[0].shape == (5, 242)
        assert torch.isfinite(before[0]).all() and torch.isfinite(no_neighbors[0]).all()
        records.append(dict(encoder=job["encoder"], train_regime=job["train_regime"],
                            training_seed=job["training_seed"], checkpoint_sha256=job["checkpoint_sha256"],
                            checkpoint_ticks=301396, a0_identity_exact=True,
                            weights_unchanged=True, restored_output_exact=True,
                            nodemlp_edge_negative_control_exact=True if job["encoder"] == "nodemlp" else None,
                            no_neighbors_max_abs_logit_change=float((before[0] - no_neighbors[0]).abs().max())))
    write_json(root / "checkpoint_validation.json", dict(
        checked_utc=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        checkpoints_checked=len(records), evaluation_source_sha256=manifest["evaluation_source_sha256"],
        snapshot_environment_seed=manifest["protocol"]["environment_seed"],
        records=records, wall_seconds=time.perf_counter() - started,
        status="passed", scope="same-snapshot invariants, not task performance"))
    print(f"PASSED checkpoint invariants: {len(records)} trained policies", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
