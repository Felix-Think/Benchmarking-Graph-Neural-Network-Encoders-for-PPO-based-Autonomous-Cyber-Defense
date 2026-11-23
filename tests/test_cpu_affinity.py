import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from acd_benchmark.metrics import cpu_affinity
from scripts.experiments.pilot_compute import build_cohorts, main, parser


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44, 45, 46]


def test_five_seed_allocation_uses_actual_cpu_ids_and_has_no_overlap():
    plan = cpu_affinity.allocate_cpu_groups(range(4, 16), SEEDS)
    assert plan["seed_cpu_ids"] == {
        "42": [4, 5],
        "43": [6, 7],
        "44": [8, 9],
        "45": [10, 11],
        "46": [12, 13],
    }
    assert plan["coordinator_cpu_ids"] == [14, 15]
    assert plan["unassigned_cpu_ids"] == []
    flattened = [cpu for group in plan["seed_cpu_ids"].values() for cpu in group]
    assert len(flattened) == len(set(flattened)) == 10
    assert not set(flattened) & set(plan["coordinator_cpu_ids"])


def test_cpu_allocation_fails_instead_of_oversubscribing():
    with pytest.raises(RuntimeError, match="Need 12 allowed logical CPUs"):
        cpu_affinity.allocate_cpu_groups(range(11), SEEDS)
    with pytest.raises(ValueError, match="positive"):
        cpu_affinity.allocate_cpu_groups(range(12), SEEDS, reserve_cpus=0)


def test_coordinator_scope_restores_affinity_after_error(monkeypatch):
    current = set(range(12))

    def change(pid, cpus):
        nonlocal current
        current = set(cpus)

    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: current.copy(), raising=False
    )
    monkeypatch.setattr(os, "sched_setaffinity", change, raising=False)
    with pytest.raises(ValueError):
        with cpu_affinity.coordinator_affinity([10, 11]):
            assert current == {10, 11}
            raise ValueError("intentional")
    assert current == set(range(12))


def test_seed_can_expand_inherited_coordinator_mask(monkeypatch):
    current = {10, 11}

    def change(pid, cpus):
        nonlocal current
        current = set(cpus)

    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: current.copy(), raising=False
    )
    monkeypatch.setattr(os, "sched_setaffinity", change, raising=False)
    monkeypatch.setenv("ACD_CPU_AFFINITY", "[0, 1]")
    assert cpu_affinity.apply_cpu_affinity_from_env() == [0, 1]


def test_partial_or_invalid_seed_binding_is_rejected(monkeypatch):
    monkeypatch.setenv("ACD_CPU_AFFINITY", "[true, 1]")
    with pytest.raises(ValueError, match="JSON list"):
        cpu_affinity.apply_cpu_affinity_from_env()
    monkeypatch.setenv("ACD_CPU_AFFINITY", "[0, 1]")
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: None, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0}, raising=False)
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu_affinity.apply_cpu_affinity_from_env()


def test_fifty_k_profile_builds_expected_jobs(tmp_path):
    profile = json.loads(
        (ROOT / "configs/experiments/five_seed_parallel_pilot_50k.json").read_text()
    )
    argv = ["--run-root", str(tmp_path / "pilot")]
    for name, value in profile.items():
        if name == "purpose":
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        elif isinstance(value, list):
            argv.extend([flag, *map(str, value)])
        else:
            argv.extend([flag, str(value)])
    args = parser().parse_args(argv)
    cohorts = build_cohorts(args)
    assert args.total_simulator_steps == 50_000
    assert args.bind_cpus and args.cpus_per_seed == args.reserve_cpus == 2
    assert len(cohorts) == 10
    assert sum(len(cohort["jobs"]) for cohort in cohorts) == 30
    assert all(len(cohort["jobs"]) == cohort["concurrency"] for cohort in cohorts)


def test_bound_preview_never_creates_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cpu_affinity, "available_cpu_ids", lambda: list(range(12)))
    root = tmp_path / "pilot"
    assert (
        main(
            ["--run-root", str(root), "--bind-cpus", "--total-simulator-steps", "50000"]
        )
        == 0
    )
    assert not root.exists()
    assert '"42": [0, 1]' in capsys.readouterr().out


def test_seed_bootstrap_does_not_import_torch_before_binding():
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.experiments.seed_worker; assert 'torch' not in sys.modules",
        ],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="Requires Linux CPU affinity"
)
def test_real_linux_child_binds_before_training_imports():
    cpus = sorted(os.sched_getaffinity(0))[:2]
    environment = {
        **os.environ,
        "ACD_CPU_AFFINITY": json.dumps(cpus),
        "PYTHONPATH": str(ROOT / "src"),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, os; from acd_benchmark.metrics.cpu_affinity import apply_cpu_affinity_from_env; apply_cpu_affinity_from_env(); print(json.dumps(sorted(os.sched_getaffinity(0))))",
        ],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == cpus
