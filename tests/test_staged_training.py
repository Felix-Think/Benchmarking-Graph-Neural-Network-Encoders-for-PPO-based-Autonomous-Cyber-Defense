from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from acd_benchmark.rl.ppo.resume import read_resume_checkpoint
from acd_benchmark.rl.ppo.training import PPOTrainingConfig, train_policy
from test_ppo_training_evaluation import TinyEpisodeEnv
from test_resume import assert_nested_equal, tiny_policy


def test_stage_pause_keeps_final_budget_batch_optimizer_and_rng(tmp_path):
    torch.set_num_threads(1)
    config = PPOTrainingConfig(
        total_simulator_steps=45,
        episodes_per_update=4,
        update_epochs=2,
        minibatch_size=4,
        action_seed_protocol="per_episode_v1",
        checkpoint_path=str(tmp_path / "reference/checkpoint.pt"),
    )
    reference = train_policy(TinyEpisodeEnv(), tiny_policy(), config)
    candidate = replace(
        config, checkpoint_path=str(tmp_path / "candidate/checkpoint.pt")
    )
    paused = train_policy(
        TinyEpisodeEnv(), tiny_policy(), candidate, stop_after_simulator_steps=15
    )
    assert paused.total_simulator_steps == 24
    assert paused.total_updates == 2
    saved = read_resume_checkpoint(tmp_path / "candidate")
    assert saved["config"]["total_simulator_steps"] == 45
    resumed = train_policy(
        TinyEpisodeEnv(), tiny_policy(), candidate, resume_checkpoint=saved
    )
    assert resumed.total_simulator_steps == reference.total_simulator_steps == 45
    actual = torch.load(tmp_path / "candidate/checkpoint.pt", map_location="cpu")
    expected = torch.load(tmp_path / "reference/checkpoint.pt", map_location="cpu")
    assert_nested_equal(actual["policy_state_dict"], expected["policy_state_dict"])
    assert_nested_equal(
        actual["optimizer_state_dict"], expected["optimizer_state_dict"]
    )
    assert actual["rng_state"]["python"] == expected["rng_state"]["python"]
    assert np.array_equal(
        actual["rng_state"]["numpy"][1], expected["rng_state"]["numpy"][1]
    )
    assert torch.equal(actual["rng_state"]["torch"], expected["rng_state"]["torch"])


def test_re_evaluating_a_completed_stage_does_not_perform_extra_update(tmp_path):
    config = PPOTrainingConfig(
        total_simulator_steps=45,
        episodes_per_update=4,
        checkpoint_path=str(tmp_path / "checkpoint.pt"),
    )
    train_policy(TinyEpisodeEnv(), tiny_policy(), config, stop_after_simulator_steps=15)
    saved = read_resume_checkpoint(tmp_path)
    result = train_policy(
        TinyEpisodeEnv(),
        tiny_policy(),
        config,
        resume_checkpoint=saved,
        stop_after_simulator_steps=15,
    )
    assert result.total_updates == saved["total_updates"]
    assert result.total_simulator_steps == 24


@pytest.mark.parametrize("stop", [0, 46])
def test_invalid_stage_stop_is_rejected(stop):
    with pytest.raises(ValueError, match="Stage stop"):
        train_policy(
            TinyEpisodeEnv(),
            tiny_policy(),
            PPOTrainingConfig(total_simulator_steps=45),
            stop_after_simulator_steps=stop,
        )


@pytest.mark.parametrize("encoder", ["nodemlp", "gcn", "graphsage", "gin", "gat"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Requires real CUDA hardware"
            ),
        ),
    ],
)
def test_native_cli_stage_resume_matches_uninterrupted_training(
    tmp_path, monkeypatch, encoder, device
):
    from scripts.training import train

    monkeypatch.setenv("ACD_GPU_LOCK_PATH", str(tmp_path / "gpu.lock"))
    base = [
        "--encoder",
        encoder,
        "--device",
        device,
        "--train-regime",
        "mixed-q",
        "--total-simulator-steps",
        "45",
        "--episode-steps",
        "10",
        "--episodes-per-update",
        "4",
        "--rollout-workers",
        "2" if device == "cuda" else "1",
        "--action-seed-protocol",
        "per_episode_v1",
        "--update-epochs",
        "1",
        "--eval-every-updates",
        "0",
        "--eval-episodes",
        "1",
        "--no-tensorboard",
        "--checkpoint-steps",
        "20",
        "45",
        "--progress-every-ticks",
        "0",
    ]
    train.run_training(
        train.build_parser().parse_args(
            base + ["--run-dir", str(tmp_path / "reference")]
        )
    )
    train.run_training(
        train.build_parser().parse_args(
            base
            + [
                "--run-dir",
                str(tmp_path / "candidate"),
                "--stop-after-simulator-steps",
                "20",
            ]
        )
    )
    directory = tmp_path / "candidate/seed_42"
    assert read_resume_checkpoint(directory)["total_simulator_steps"] == 36
    train.run_training(
        train.build_parser().parse_args(
            base + ["--run-dir", str(tmp_path / "candidate"), "--resume"]
        )
    )
    actual = torch.load(directory / "checkpoint.pt", map_location="cpu")
    expected = torch.load(
        tmp_path / "reference/seed_42/checkpoint.pt", map_location="cpu"
    )
    assert_nested_equal(
        actual["policy_state_dict"], expected["policy_state_dict"], device == "cuda"
    )
    assert_nested_equal(
        actual["optimizer_state_dict"],
        expected["optimizer_state_dict"],
        device == "cuda",
    )
    assert actual["total_simulator_steps"] == 45
    compute = json.loads((directory / "compute_summary.json").read_text())
    assert compute["session_start_committed_ticks"] == 36
    assert compute["planned_final_simulator_steps"] == 45
