from pathlib import Path

from scripts.experiments.local_cpu_parallel import command_for, pressure_reason
from scripts.experiments.pilot_compute import build_cohorts, parser
from scripts.training.train import build_parser


def test_local_five_seeds_keep_batch_and_rng_protocol_without_extra_workers():
    command = command_for(Path("/tmp/local-cpu"), 50000)
    arguments = command[command.index("scripts.experiments.pilot_compute") + 1 :]
    args = parser().parse_args(arguments)
    cohorts = build_cohorts(args)
    assert args.concurrency == [5]
    assert args.device == "cpu" and not args.bind_cpus
    assert len(cohorts) == 1 and len(cohorts[0]["jobs"]) == 5
    for job in cohorts[0]["jobs"]:
        training = build_parser().parse_args(job["arguments"])
        assert training.rollout_workers == 1
        assert training.torch_threads == 1
        assert training.episodes_per_update == 4
        assert training.action_seed_protocol == "per_episode_v1"
        assert training.total_simulator_steps == 50000


def test_memory_guard_limits_and_safe_case():
    assert pressure_reason(100, 0, 200, 500) == "available_ram_below_limit"
    assert pressure_reason(300, 600, 200, 500) == "system_swap_growth_above_limit"
    assert pressure_reason(300, 400, 200, 500) is None
