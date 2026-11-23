import json
from threading import Event, Thread

import pytest
import torch

from acd_benchmark.metrics.compute import ComputeMetrics
from acd_benchmark.metrics.gpu_gate import gpu_region
from acd_benchmark.metrics.gpu_telemetry import GPUTelemetry, parse_sample
from scripts.experiments.pilot_compute import build_cohorts, main, parser, summarize_job
from scripts.training.train import build_parser


def test_pilot_defaults_cover_all_five_encoders_and_separate_seed_outputs(tmp_path):
    args = parser().parse_args(["--run-root", str(tmp_path / "pilot")])
    cohorts = build_cohorts(args)
    assert len(cohorts) == 10
    assert sum(len(cohort["jobs"]) for cohort in cohorts) == 30
    directories = []
    for cohort in cohorts:
        for job in cohort["jobs"]:
            settings = build_parser().parse_args(job["arguments"])
            assert settings.total_simulator_steps == 10_000
            assert settings.rollout_workers == 2
            assert settings.action_seed_protocol == "per_episode_v1"
            assert settings.eval_every_updates == 0
            assert settings.eval_episodes == 1
            assert not settings.checkpoint_steps
            assert not settings.eval_retentions
            directories.append(job["directory"])
    assert len(set(directories)) == len(directories)


def test_preview_creates_no_runs_and_rejects_bad_concurrency(tmp_path):
    root = tmp_path / "pilot"
    assert main(["--run-root", str(root)]) == 0
    assert not root.exists()
    args = parser().parse_args(["--run-root", str(root), "--concurrency", "6"])
    with pytest.raises(ValueError, match="Concurrency"):
        build_cohorts(args)


def test_gpu_request_never_silently_falls_back_to_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = tmp_path / "pilot"
    with pytest.raises(RuntimeError, match="No CPU fallback"):
        main(["--run-root", str(root), "--encoders", "gat", "--run"])
    assert not root.exists()


def test_gpu_gate_is_nested_exception_safe_and_preserves_rng(monkeypatch, tmp_path):
    path = tmp_path / "gpu.lock"
    monkeypatch.setenv("ACD_GPU_LOCK_PATH", str(path))
    calls = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: calls.append(str(device))
    )
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        with gpu_region("cuda:0") as outer:
            with gpu_region("cuda:0") as inner:
                assert outer["enabled"] and inner["wait_seconds"] == 0
                raise ValueError("intentional")
    with gpu_region("cuda:0"):
        pass
    assert calls == ["cuda:0", "cuda:0"]
    assert torch.equal(rng, torch.get_rng_state())
    with gpu_region("cpu") as cpu:
        assert cpu == {"enabled": False, "wait_seconds": 0.0}


def test_gpu_gate_serializes_participating_threads(monkeypatch, tmp_path):
    monkeypatch.setenv("ACD_GPU_LOCK_PATH", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    entered = Event()
    release = Event()
    second_entered = Event()

    def first():
        with gpu_region("cuda"):
            entered.set()
            release.wait(timeout=5)

    def second():
        with gpu_region("cuda"):
            second_entered.set()

    one = Thread(target=first)
    two = Thread(target=second)
    one.start()
    assert entered.wait(timeout=3)
    two.start()
    try:
        assert not second_entered.wait(timeout=0.05)
    finally:
        release.set()
        one.join(timeout=5)
        two.join(timeout=5)
    assert second_entered.is_set()


def test_gpu_queue_cost_survives_resume_without_becoming_ppo_time():
    metrics = ComputeMetrics()
    metrics.record_gpu_queue({"enabled": True, "wait_seconds": 1.25})
    metrics.record_gpu_queue({"enabled": False, "wait_seconds": 0})
    result = metrics.summary()
    assert result["gpu_queue_wait_seconds"] == 1.25
    assert result["gpu_queue_acquisitions"] == 1
    restored = ComputeMetrics()
    restored.load_summary(result)
    assert restored.summary()["gpu_queue_wait_seconds"] == 1.25


def test_telemetry_missing_values_and_device_energy_scope(tmp_path):
    sample = parse_sample(
        "0, GPU-example, NVIDIA L4, 550.54, 40, 20, 500, 23034, [N/A]"
    )
    assert sample["power.draw"] is None
    assert sample["memory.used"] == 500
    assert sample["driver_version"] == "550.54"
    monitor = GPUTelemetry(tmp_path / "samples.jsonl", enabled=False)
    monitor.devices = {
        "GPU-example": [
            (0, {**sample, "power.draw": 10}),
            (2, {**sample, "power.draw": 20}),
        ]
    }
    summary = monitor.summary()
    assert summary["devices"][0]["board_energy_joules_sampled"] == 30
    assert summary["devices"][0]["energy_observation_seconds"] == 2
    assert "not_per_seed" in summary["scope"]


def test_short_run_summary_uses_actual_ticks_and_no_fake_sample_std(tmp_path):
    config = dict(
        encoder="gin",
        train_regime="mixed-q",
        device="cpu",
        parameter_count=118987,
        encoder_parameter_count=17602,
        total_simulator_steps=10_000,
    )
    training = dict(
        total_updates=1,
        total_policy_decisions=10,
        total_simulator_steps=10479,
        total_episodes=21,
        episode_returns=[-1, -3],
    )
    metrics = {
        "training_seconds": 20,
        "ppo_update/wall_seconds": 2,
        "rollout/wall_seconds": 17,
        "gpu_queue_wait_seconds": 1,
        "gpu_queue_acquisitions": 1,
    }
    compute = dict(
        training_compute_metrics=metrics,
        training_with_validation_seconds=21,
        training_start_unix_ns=100,
        training_end_unix_ns=200,
        final_evaluation_wall_seconds=3,
    )
    for name, content in (
        ("config", config),
        ("training_summary", training),
        ("compute_summary", compute),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    (tmp_path / "training_history.jsonl").write_text(
        json.dumps(
            {
                "optimizer_steps": 2,
                "early_stopped": False,
                "compute/ppo_update/wall_seconds": 2,
            }
        )
        + "\n"
    )
    result = summarize_job({"directory": str(tmp_path), "seed": 42}, 25)
    assert result["actual_ticks"] == 10479
    assert result["requested_ticks"] == 10_000
    assert result["ppo_ms_per_update_after_first"] is None
    assert result["train_return_mean"] == -2
    assert result["cuda_peak_allocated_bytes"] is None
