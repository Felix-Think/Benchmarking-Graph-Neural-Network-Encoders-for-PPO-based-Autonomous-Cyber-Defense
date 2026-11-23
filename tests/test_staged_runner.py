import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts.experiments.run_parallel_staged import build_cohorts, expected_stage_ticks
from scripts.experiments.staged_backup import CheckpointBackup, restore_backup


def test_stage_boundaries_keep_continuous_four_episode_updates():
    assert expected_stage_ticks(300000, 500000, 500, 4) == 301396
    assert expected_stage_ticks(500000, 500000, 500, 4) == 500497
    assert expected_stage_ticks(20, 45, 10, 4) == 36


def test_staged_jobs_keep_planned_budget_and_evaluation_protocol(tmp_path):
    config = {
        "encoders": ["gcn", "gin", "gat"],
        "train_regimes": ["full", "mixed-q"],
        "seeds": [42, 43, 44, 45, 46],
        "training": {
            "total_simulator_steps": 500000,
            "episodes_per_update": 4,
            "eval_episodes": 30,
            "eval_retentions": [1, 0.75, 0.5, 0.25],
            "checkpoint_steps": [100000, 200000, 300000, 400000, 500000],
        },
    }
    cohorts = build_cohorts(config, tmp_path, 300000)
    assert len(cohorts) == 6
    assert all(len(cohort["jobs"]) == 5 for cohort in cohorts)
    for cohort in cohorts:
        for job in cohort["jobs"]:
            args = job["arguments"]
            assert args[args.index("--total-simulator-steps") + 1] == "500000"
            assert args[args.index("--stop-after-simulator-steps") + 1] == "300000"
            assert args[args.index("--eval-episodes") + 1] == "30"


def test_committed_checkpoint_backup_and_verified_restore(tmp_path):
    root, cloud, restored = (
        tmp_path / "local",
        tmp_path / "cloud",
        tmp_path / "restored",
    )
    relative = Path("runs/gcn/mixed-q/seed_42")
    directory = root / relative
    directory.mkdir(parents=True)
    payload = {
        "resume_committed": True,
        "total_simulator_steps": 36,
        "policy_state_dict": {"weight": torch.tensor([1.0])},
    }
    torch.save(payload, directory / "latest_checkpoint.pt")
    (directory / "config.json").write_text('{"seed":42}')
    cloud.mkdir()
    manifest = {
        "source_sha256": "source",
        "cohorts": [{"jobs": [{"relative_directory": str(relative)}]}],
    }
    (cloud / "manifest.json").write_text(json.dumps(manifest))
    backup = CheckpointBackup(
        root, cloud, [{"directory": str(directory), "seed": 42}], "source"
    )
    backup(force=True)
    result = restore_backup(cloud, restored)
    assert len(result) == 1
    recovered = torch.load(
        restored / relative / "latest_checkpoint.pt", map_location="cpu"
    )
    assert recovered["total_simulator_steps"] == 36
    assert torch.equal(recovered["policy_state_dict"]["weight"], torch.tensor([1.0]))
    old_hash = hashlib.sha256(
        (directory / "latest_checkpoint.pt").read_bytes()
    ).hexdigest()
    assert (
        old_hash
        == hashlib.sha256(
            (restored / relative / "latest_checkpoint.pt").read_bytes()
        ).hexdigest()
    )
    generation = next((cloud / "recovery" / relative).glob("step_*"))
    (generation / "latest_checkpoint.pt").write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="checksum"):
        restore_backup(cloud, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
