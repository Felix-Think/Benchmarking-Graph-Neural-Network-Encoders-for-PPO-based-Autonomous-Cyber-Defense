import json
from pathlib import Path

import numpy as np
import pytest
import torch

from acd_benchmark.cyber.benchmark_env import make_benchmark_env
from acd_benchmark.rl.policies.factory import build_policy
from scripts.training.train import build_parser, _json_ready_args


ROOT = Path(__file__).resolve().parents[1]


def configuration(encoder):
    config = json.loads(
        (ROOT / "configs/experiments/encoder_retention_500k_cuda.json").read_text()
    )["training"]
    return {
        **config,
        "policy_type": f"structured_{encoder}",
        "encoder": encoder,
        "canonical_schema": "v2",
        "observation_dim": 5185,
        "num_actions": 242,
        "episode_steps": 10,
        "seed": 42,
    }


@pytest.mark.parametrize("encoder,expected", [("gin", 118987), ("gat", 120265)])
def test_new_encoder_shared_heads_parameter_budget_and_checkpoint(encoder, expected):
    torch.set_num_threads(1)
    config = configuration(encoder)
    policy = build_policy(config)
    reference = build_policy(configuration("nodemlp"))
    count = sum(parameter.numel() for parameter in policy.parameters())
    assert count == expected
    reference_count = sum(parameter.numel() for parameter in reference.parameters())
    assert abs(count / reference_count - 1) < 0.01
    shared = {
        key: value.shape
        for key, value in policy.state_dict().items()
        if not key.startswith("convolutions.")
    }
    original = {
        key: value.shape
        for key, value in reference.state_dict().items()
        if not key.startswith("node_encoder.")
    }
    assert shared == original
    replica = build_policy(config)
    replica.load_state_dict(policy.state_dict(), strict=True)


@pytest.mark.parametrize("encoder", ["gin", "gat"])
def test_new_encoder_action_mask_gradient_and_batch_isolation(encoder):
    torch.set_num_threads(1)
    config = configuration(encoder)
    env = make_benchmark_env(config, seed=42)
    try:
        observations, infos = env.reset(seed=42)
        batch = torch.tensor(np.stack(list(observations.values())), dtype=torch.float32)
        masks = torch.tensor(
            np.stack([infos[agent]["action_mask"] for agent in observations]),
            dtype=torch.bool,
        )
        policy = build_policy(config)
        actions, log_probs, entropy, values = policy.get_action_and_value(
            batch, action_mask=masks
        )
        assert actions.shape == log_probs.shape == entropy.shape == values.shape == (5,)
        assert masks.gather(1, actions[:, None]).all()
        assert torch.isfinite(log_probs).all() and torch.isfinite(values).all()
        (values.square().mean() - log_probs.mean()).backward()
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in policy.convolutions.parameters()
        )
        policy.eval()
        with torch.no_grad():
            combined_logits, combined_values = policy(batch)
            for index in range(5):
                logits, value = policy(batch[index : index + 1])
                torch.testing.assert_close(
                    logits[0], combined_logits[index], rtol=1e-4, atol=1e-5
                )
                torch.testing.assert_close(
                    value[0], combined_values[index], rtol=1e-4, atol=1e-5
                )
    finally:
        if hasattr(env, "close"):
            env.close()


@pytest.mark.parametrize("encoder", ["gin", "gat"])
def test_new_encoder_host_permutation_equivariance(encoder):
    torch.set_num_threads(1)
    policy = build_policy(configuration(encoder))
    nodes = torch.randn(1, 57, 79)
    membership = torch.zeros(1, 48, 9)
    membership[0, torch.arange(48), torch.arange(48) % 9] = 1
    structural = torch.eye(9).unsqueeze(0)
    host_order = torch.arange(48).flip(0)
    node_order = torch.cat((torch.arange(9), host_order + 9))
    with torch.no_grad():
        original = policy.encode_nodes(nodes, membership, structural)
        permuted = policy.encode_nodes(
            nodes[:, node_order], membership[:, host_order], structural
        )
    torch.testing.assert_close(permuted, original[:, node_order], rtol=1e-4, atol=1e-5)


def test_cli_keeps_old_encoder_resume_keys_unchanged():
    parser = build_parser()
    old = parser.parse_args(["--encoder", "gcn", "--run-dir", "/tmp/example"])
    assert not any(key.startswith(("gin_", "gat_")) for key in _json_ready_args(old))
    gat = parser.parse_args(["--encoder", "gat", "--run-dir", "/tmp/example"])
    assert _json_ready_args(gat)["gat_heads"] == 4


@pytest.mark.parametrize("encoder", ["gin", "gat"])
def test_cpu_policy_latency_uses_checkpoint_and_fixed_real_inputs(tmp_path, encoder):
    from acd_benchmark.metrics.policy_latency import benchmark_cpu_policy

    config = configuration(encoder)
    policy = build_policy(config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save({"policy_state_dict": policy.state_dict()}, tmp_path / "checkpoint.pt")
    result = benchmark_cpu_policy(tmp_path, repeats=3, warmup=1)
    assert result["encoder"] == encoder
    assert result["timed_calls"] == 3
    assert result["batch_size"] == 1
    assert result["latency_ms_mean"] > 0
    assert result["policy_calls_per_second"] > 0
    assert len(result["input_sha256"]) == len(result["checkpoint_sha256"]) == 64
