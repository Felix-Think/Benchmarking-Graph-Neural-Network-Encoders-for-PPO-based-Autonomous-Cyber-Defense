"""Bind a learner before Torch imports; spawned CPU workers inherit its group."""

from acd_benchmark.metrics.cpu_affinity import apply_cpu_affinity_from_env


def main():
    cpu_ids = apply_cpu_affinity_from_env()
    print(f"seed_process_cpu_affinity={cpu_ids}", flush=True)
    from scripts.training.train import build_parser, run_training

    run_training(build_parser().parse_args())


if __name__ == "__main__":
    main()
