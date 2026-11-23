"""10k-tick single-run / parallel-seed pilot. Preview unless --run is supplied."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter, sleep

from scripts.experiments.run_encoder_matrix import (
    REPO,
    fingerprint,
    source_files,
    write_json,
)


ENCODERS = ("nodemlp", "gcn", "graphsage", "gin", "gat")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs/experiments/encoder_retention_500k_cuda.json",
    )
    result.add_argument(
        "--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS)
    )
    result.add_argument(
        "--train-regime", choices=("full", "mixed-q"), default="mixed-q"
    )
    result.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    result.add_argument("--concurrency", type=int, nargs="+", default=[1, 5])
    result.add_argument("--total-simulator-steps", type=int, default=10_000)
    result.add_argument("--episode-steps", type=int, default=500)
    result.add_argument("--device", default="cuda")
    result.add_argument("--rollout-workers", type=int, choices=(1, 2, 3), default=2)
    result.add_argument("--update-epochs", type=int, default=4)
    result.add_argument(
        "--bind-cpus",
        action="store_true",
        help="Require disjoint Linux CPU groups per seed",
    )
    result.add_argument("--cpus-per-seed", type=int, default=2)
    result.add_argument("--reserve-cpus", type=int, default=2)
    result.add_argument("--progress-interval-seconds", type=float, default=30)
    result.add_argument(
        "--inference-repeats",
        type=int,
        default=100,
        help="CPU policy-call benchmark after all training; 0 disables",
    )
    result.add_argument("--run-root", type=Path, required=True)
    result.add_argument(
        "--backup-dir",
        type=Path,
        help="Optional new directory for backups after completed cohorts, outside timed regions",
    )
    result.add_argument(
        "--gpu-lock-path",
        type=Path,
        default=Path(tempfile.gettempdir()) / "acd-pilot-cuda.lock",
    )
    result.add_argument(
        "--compute-units-per-hour",
        type=float,
        help="Optional fixed-rate estimate, not actual Colab billing",
    )
    result.add_argument("--run", action="store_true")
    return result


def build_cohorts(args):
    if (
        args.total_simulator_steps <= 0
        or args.episode_steps < 2
        or args.update_epochs <= 0
    ):
        raise ValueError(
            "Positive budget/update epochs and episode_steps >= 2 required"
        )
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        raise ValueError("Training seeds must be unique")
    if len(set(args.encoders)) != len(args.encoders):
        raise ValueError("Encoders must be unique")
    if len(set(args.concurrency)) != len(args.concurrency):
        raise ValueError("Concurrency levels must be unique")
    if any(not 1 <= count <= len(args.seeds) for count in args.concurrency):
        raise ValueError("Concurrency must be between 1 and the number of seeds")
    if args.compute_units_per_hour is not None and args.compute_units_per_hour <= 0:
        raise ValueError("Compute-unit rate must be positive")
    if args.inference_repeats < 0:
        raise ValueError("Inference repeats must be nonnegative")
    if args.progress_interval_seconds <= 0:
        raise ValueError("Progress interval must be positive")
    if args.bind_cpus and args.cpus_per_seed < args.rollout_workers:
        raise ValueError(
            "CPU group must have at least one logical CPU per rollout worker"
        )
    base = json.loads(args.config.read_text())["training"]
    cohorts = []
    for encoder in args.encoders:
        for count in args.concurrency:
            directory = args.run_root.resolve() / encoder / f"concurrent_{count}"
            jobs = []
            for seed in args.seeds[:count]:
                settings = {
                    **base,
                    "encoder": encoder,
                    "train_regime": args.train_regime,
                    "seed": seed,
                    "run_dir": str(directory),
                    "device": args.device,
                    "total_simulator_steps": args.total_simulator_steps,
                    "episode_steps": args.episode_steps,
                    "rollout_workers": args.rollout_workers,
                    "update_epochs": args.update_epochs,
                    "torch_threads": 1,
                    "checkpoint_steps": [],
                    "eval_retentions": [],
                    "eval_every_updates": 0,
                    "eval_episodes": 1,
                    "periodic_eval_episodes": 1,
                    "no_tensorboard": True,
                    "print_every_updates": 1,
                    "progress_every_ticks": 0,
                    "action_seed_protocol": "per_episode_v1",
                }
                arguments = []
                for name, value in settings.items():
                    option = "--" + name.replace("_", "-")
                    if isinstance(value, bool):
                        if value:
                            arguments.append(option)
                    elif isinstance(value, list):
                        if value:
                            arguments.extend([option, *map(str, value)])
                    else:
                        arguments.extend([option, str(value)])
                jobs.append(
                    {
                        "seed": seed,
                        "directory": str(directory / f"seed_{seed}"),
                        "arguments": arguments,
                    }
                )
            cohorts.append(
                {
                    "encoder": encoder,
                    "concurrency": count,
                    "directory": str(directory),
                    "jobs": jobs,
                }
            )
    return cohorts


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def backup_progress(root, destination, cohort=None):
    if destination is None:
        return
    if cohort is not None:
        source = Path(cohort["directory"])
        shutil.copytree(source, destination / source.relative_to(root))
    for name in (
        "manifest.json",
        "source_snapshot.tar.gz",
        "working_changes.patch",
        "summary.json",
        "runs.csv",
        "cohorts.csv",
        "inference_cpu.json",
        "inference_cpu.csv",
    ):
        if (root / name).is_file():
            shutil.copy2(root / name, destination / name)


def summarize_job(job, process_seconds):
    root = Path(job["directory"])
    config = json.loads((root / "config.json").read_text())
    training = json.loads((root / "training_summary.json").read_text())
    compute = json.loads((root / "compute_summary.json").read_text())
    history = [
        json.loads(line)
        for line in (root / "training_history.jsonl").read_text().splitlines()
    ]
    metrics = compute["training_compute_metrics"]
    updates = training["total_updates"]
    decisions = training["total_policy_decisions"]
    optimizer_steps = sum(row["optimizer_steps"] for row in history)
    update_seconds = metrics["ppo_update/wall_seconds"]
    first_update_seconds = history[0]["compute/ppo_update/wall_seconds"]
    wall = metrics["training_seconds"]
    previous_compute = compute.get("session_start_compute_metrics", {})
    session_ticks = training["total_simulator_steps"] - compute.get("session_start_committed_ticks", 0)
    return {
        "seed": job["seed"],
        "encoder": config["encoder"],
        "train_regime": config["train_regime"],
        "device": config["device"],
        "cpu_affinity_ids": config.get("compute_metadata", {}).get("cpu_affinity_ids"),
        "parameter_count": config["parameter_count"],
        "encoder_parameter_count": config["encoder_parameter_count"],
        "requested_ticks": config["total_simulator_steps"],
        "actual_ticks": training["total_simulator_steps"],
        "session_committed_ticks": session_ticks,
        "session_training_seconds": wall - previous_compute.get("training_seconds", 0),
        "session_ppo_updates": updates - compute.get("session_start_updates", 0),
        "episodes": training["total_episodes"],
        "decisions": decisions,
        "ppo_updates": updates,
        "optimizer_steps": optimizer_steps,
        "kl_early_stopped_updates": sum(bool(row["early_stopped"]) for row in history),
        "process_wall_seconds": process_seconds,
        "training_seconds_including_gpu_wait": wall,
        "training_with_io_seconds": compute["training_with_validation_seconds"],
        "training_start_unix_ns": compute["training_start_unix_ns"],
        "training_end_unix_ns": compute["training_end_unix_ns"],
        "final_evaluation_seconds": compute["final_evaluation_wall_seconds"],
        "rollout_seconds": metrics["rollout/wall_seconds"],
        "ppo_update_seconds_excluding_gpu_queue": update_seconds,
        "gpu_queue_wait_seconds": metrics["gpu_queue_wait_seconds"],
        "gpu_queue_acquisitions": metrics["gpu_queue_acquisitions"],
        "policy_sync_gpu_wait_seconds": metrics.get("policy_sync_gpu_wait_seconds", 0),
        "policy_sync_copy_seconds": metrics.get("policy_sync_copy_seconds", 0),
        "cpu_collection_wall_seconds": metrics.get("cpu_collection_wall_seconds", 0),
        "session_gpu_queue_wait_seconds": metrics["gpu_queue_wait_seconds"] - previous_compute.get("gpu_queue_wait_seconds", 0),
        "session_policy_sync_gpu_wait_seconds": metrics.get("policy_sync_gpu_wait_seconds", 0) - previous_compute.get("policy_sync_gpu_wait_seconds", 0),
        "ticks_per_training_second": training["total_simulator_steps"] / wall,
        "decisions_per_training_second": decisions / wall,
        "ppo_ms_per_update": 1000 * update_seconds / updates,
        "ppo_ms_per_update_after_first": 1000
        * (update_seconds - first_update_seconds)
        / (updates - 1)
        if updates > 1
        else None,
        "ppo_ms_per_optimizer_step": 1000 * update_seconds / optimizer_steps,
        "cpu_seconds_sampled": metrics.get("cpu_seconds_sampled"),
        "cpu_mean_percent": metrics.get("cpu_mean_percent"),
        "peak_process_tree_rss_bytes_sampled": metrics.get(
            "peak_process_tree_rss_bytes_sampled"
        ),
        "cuda_peak_allocated_bytes": metrics.get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": metrics.get("cuda_peak_reserved_bytes"),
        "resource_read_errors": metrics.get("resource_read_errors"),
        "train_return_mean": statistics.mean(training["episode_returns"]),
        "directory": str(root),
    }


def stop_children(children):
    for child, *_ in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for child, *_ in children:
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def run_cohort(cohort, args, *, resume=False, checkpoint_backup=None):
    from acd_benchmark.metrics.resources import ResourceMonitor
    from acd_benchmark.metrics.gpu_telemetry import GPUTelemetry

    root = Path(cohort["directory"])
    root.mkdir(parents=True, exist_ok=resume)
    children = []
    completed = []
    started = perf_counter()
    monitor = ResourceMonitor("cpu")
    telemetry = GPUTelemetry(
        root / "gpu_samples.jsonl", enabled=args.device.startswith("cuda")
    )
    pyg_cache = tempfile.TemporaryDirectory(prefix="acd-pilot-learners-")
    try:
        with monitor, telemetry:
            for job in cohort["jobs"]:
                directory = Path(job["directory"])
                directory.mkdir(exist_ok=resume)
                arguments = list(job["arguments"])
                if resume and (directory / "config.json").is_file():
                    if not (directory / "latest_checkpoint.pt").is_file():
                        raise RuntimeError(f"Config exists without committed checkpoint: {directory}")
                    arguments.append("--resume")
                log = (directory / "console.log").open("ab" if resume else "xb")
                environment = {
                    **os.environ,
                    "PYTHONHASHSEED": str(job["seed"]),
                    "PYTHONUNBUFFERED": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1",
                    "PYG_HOME": f"{pyg_cache.name}/seed_{job['seed']}",
                }
                environment.pop("ACD_GPU_LOCK_PATH", None)
                environment.pop("ACD_CPU_AFFINITY", None)
                if "cpu_ids" in job:
                    environment["ACD_CPU_AFFINITY"] = json.dumps(job["cpu_ids"])
                if args.device.startswith("cuda"):
                    environment["ACD_GPU_LOCK_PATH"] = str(args.gpu_lock_path.resolve())
                try:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "scripts.experiments.seed_worker"
                            if "cpu_ids" in job
                            else "scripts.training.train",
                            *arguments,
                        ],
                        cwd=REPO,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except BaseException:
                    log.close()
                    raise
                children.append((child, job, log, perf_counter()))
                print(
                    f"START {cohort['encoder']} n={cohort['concurrency']} seed={job['seed']}",
                    flush=True,
                )
            pending = list(children)
            last_progress = perf_counter()
            while pending:
                if checkpoint_backup is not None:
                    checkpoint_backup()
                for item in list(pending):
                    child, job, log, job_started = item
                    code = child.poll()
                    if code is None:
                        continue
                    log.close()
                    pending.remove(item)
                    if code:
                        raise RuntimeError(
                            f"Training failed ({code}); see {job['directory']}/console.log"
                        )
                    completed.append(summarize_job(job, perf_counter() - job_started))
                    print(f"DONE {cohort['encoder']} seed={job['seed']}", flush=True)
                if pending:
                    if perf_counter() - last_progress >= args.progress_interval_seconds:
                        for _, job, _, _ in pending:
                            path = Path(job["directory"]) / "training_history.jsonl"
                            progress = "initializing or collecting first rollout"
                            if path.is_file():
                                for line in reversed(path.read_text().splitlines()):
                                    try:
                                        record = json.loads(line)
                                    except json.JSONDecodeError:
                                        continue
                                    progress = f"ticks={record['global_step']} update={record['update']}"
                                    break
                            print(
                                f"PROGRESS {cohort['encoder']} seed={job['seed']} {progress}",
                                flush=True,
                            )
                        last_progress = perf_counter()
                    sleep(0.2)
    except BaseException as exc:
        stop_children(children)
        backup_error = None
        if checkpoint_backup is not None:
            try:
                checkpoint_backup(force=True)
            except Exception as error:
                backup_error = repr(error)
        write_json(root / "failure.json", {"error": repr(exc), "backup_error": backup_error, "completed": completed})
        raise
    finally:
        for _, _, log, _ in children:
            log.close()
        pyg_cache.cleanup()
    wall = perf_counter() - started
    completed.sort(key=lambda row: row["seed"])
    total_ticks = sum(row["actual_ticks"] for row in completed)
    session_ticks = sum(row["session_committed_ticks"] for row in completed)
    training_window = (
        max(row["training_end_unix_ns"] for row in completed)
        - min(row["training_start_unix_ns"] for row in completed)
    ) / 1e9
    cohort_resources = monitor.summary()
    summary = {
        "encoder": cohort["encoder"],
        "concurrency": cohort["concurrency"],
        "status": "completed",
        "actual_ticks": total_ticks,
        "session_committed_ticks": session_ticks,
        "cohort_wall_seconds_including_startup_and_eval": wall,
        "cohort_training_window_seconds": training_window,
        "aggregate_ticks_per_wall_second": session_ticks / wall,
        "aggregate_ticks_per_training_window_second": session_ticks / training_window if training_window else None,
        "cohort_cpu_seconds_sampled": cohort_resources["cpu_seconds_sampled"],
        "cohort_peak_rss_bytes_sampled": cohort_resources[
            "peak_process_tree_rss_bytes_sampled"
        ],
        "cohort_resource_read_errors": cohort_resources["resource_read_errors"],
        "sum_ppo_update_seconds": sum(
            row["ppo_update_seconds_excluding_gpu_queue"] for row in completed
        ),
        "sum_gpu_queue_wait_seconds": sum(
            row["gpu_queue_wait_seconds"] for row in completed
        ),
        "run_wall_seconds_mean": statistics.mean(
            row["process_wall_seconds"] for row in completed
        ),
        "run_wall_seconds_sample_std": statistics.stdev(
            row["process_wall_seconds"] for row in completed
        )
        if len(completed) > 1
        else None,
        "allocated_runtime_hours": wall / 3600,
        "compute_units_estimate_at_fixed_rate": wall
        / 3600
        * args.compute_units_per_hour
        if args.compute_units_per_hour
        else None,
        "compute_units_per_hour_assumption": args.compute_units_per_hour,
        "gpu_telemetry": telemetry.summary(),
        "runs": completed,
    }
    write_json(root / "cohort_summary.json", summary)
    if checkpoint_backup is not None:
        checkpoint_backup(force=True)
    return summary


def main(argv=None):
    args = parser().parse_args(argv)
    cohorts = build_cohorts(args)
    allocation = None
    if args.bind_cpus:
        from acd_benchmark.metrics.cpu_affinity import (
            allocate_cpu_groups,
            available_cpu_ids,
        )

        allocation = allocate_cpu_groups(
            available_cpu_ids(),
            args.seeds[: max(args.concurrency)],
            args.cpus_per_seed,
            args.reserve_cpus,
        )
        for cohort in cohorts:
            for job in cohort["jobs"]:
                job["cpu_ids"] = allocation["seed_cpu_ids"][str(job["seed"])]
        print("CPU ALLOCATION " + json.dumps(allocation), flush=True)
    jobs = sum(len(cohort["jobs"]) for cohort in cohorts)
    actual_per_job = math.ceil(
        args.total_simulator_steps / (args.episode_steps - 1)
    ) * (args.episode_steps - 1)
    print(
        f"PILOT ONLY: {jobs} runs; requested={args.total_simulator_steps} ticks/run; "
        f"whole-episode actual={actual_per_job} ticks/run; device={args.device}",
        flush=True,
    )
    for cohort in cohorts:
        print(
            f"  {cohort['encoder']} {args.train_regime}: {cohort['concurrency']} simultaneous seed(s)",
            flush=True,
        )
    if not args.run:
        print("Preview only. Add --run to execute.")
        return 0
    from acd_benchmark.metrics.cpu_affinity import coordinator_affinity

    previous_handler = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with coordinator_affinity(
            allocation["coordinator_cpu_ids"] if allocation else None
        ):
            return execute_campaign(args, cohorts, allocation)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def execute_campaign(args, cohorts, allocation):
    from acd_benchmark.metrics.resources import runtime_metadata
    from acd_benchmark.rl.runtime import learner_device

    device = learner_device(args.device)
    metadata = runtime_metadata(device)
    root = args.run_root.resolve()
    backup = args.backup_dir.resolve() if args.backup_dir else None
    if backup is not None:
        if backup == root or backup.is_relative_to(root) or root.is_relative_to(backup):
            raise ValueError("Backup and run roots must be separate directories")
        if backup.exists():
            raise FileExistsError(f"Backup already exists: {backup}")
    root.mkdir(parents=True, exist_ok=False)
    if backup is not None:
        backup.mkdir(parents=True, exist_ok=False)
    paths = source_files()
    digest = fingerprint(paths)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "compute_pilot_not_full_benchmark_evidence",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "source_sha256": digest,
        "compute_metadata": metadata,
        "cpu_allocation": allocation,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cohorts": cohorts,
        "notes": [
            "One seed is the single-run reference, not a measured five-run serial baseline.",
            "Concurrency results include shared CPU/memory/IO contention.",
            "PPO time excludes GPU-queue wait; it is not encoder-only kernel time.",
            "First-update startup is reported, with a separate post-first-update mean.",
            "Two final CPU evaluation episodes per run are excluded from training stage metrics.",
            "GPU telemetry is device-wide and includes other processes, if any.",
            "Missing telemetry is null, not zero. Cost estimates are not billing records.",
        ],
    }
    write_json(root / "manifest.json", manifest)
    with tarfile.open(root / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=path.relative_to(REPO))
    diff = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, capture_output=True)
    (root / "working_changes.patch").write_bytes(diff.stdout)
    backup_progress(root, backup)
    summaries = []
    started = perf_counter()
    try:
        for cohort in cohorts:
            if fingerprint(source_files()) != digest:
                raise RuntimeError(
                    "Source changed during pilot; refusing mixed versions"
                )
            summaries.append(run_cohort(cohort, args))
            reference = next(
                (
                    item
                    for item in summaries
                    if item["encoder"] == cohort["encoder"] and item["concurrency"] == 1
                ),
                None,
            )
            if reference:
                summaries[-1]["throughput_ratio_to_single_seed_reference"] = (
                    summaries[-1]["aggregate_ticks_per_training_window_second"]
                    / reference["aggregate_ticks_per_training_window_second"]
                )
            write_json(Path(cohort["directory"]) / "cohort_summary.json", summaries[-1])
            write_json(
                root / "summary.json", {"status": "running", "cohorts": summaries}
            )
            write_csv(
                root / "runs.csv",
                [
                    {"concurrency": item["concurrency"], **row}
                    for item in summaries
                    for row in item["runs"]
                ],
            )
            write_csv(
                root / "cohorts.csv",
                [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in ("runs", "gpu_telemetry")
                    }
                    for item in summaries
                ],
            )
            backup_progress(root, backup, cohort)
    except BaseException as exc:
        write_json(
            root / "summary.json",
            {"status": "failed", "error": str(exc), "cohorts": summaries},
        )
        raise
    inference = []
    try:
        if args.inference_repeats:
            from acd_benchmark.metrics.policy_latency import benchmark_cpu_policy

            for encoder in args.encoders:
                source = next(item for item in summaries if item["encoder"] == encoder)
                inference.append(
                    benchmark_cpu_policy(
                        source["runs"][0]["directory"], repeats=args.inference_repeats
                    )
                )
            write_json(root / "inference_cpu.json", {"measurements": inference})
            write_csv(root / "inference_cpu.csv", inference)
    except BaseException as exc:
        write_json(
            root / "summary.json",
            {"status": "inference_failed", "error": str(exc), "cohorts": summaries},
        )
        backup_progress(root, backup)
        raise
    wall = perf_counter() - started
    write_json(
        root / "summary.json",
        {
            "status": "completed",
            "campaign_wall_seconds": wall,
            "campaign_compute_units_estimate": wall / 3600 * args.compute_units_per_hour
            if args.compute_units_per_hour
            else None,
            "cohorts": summaries,
            "inference_cpu": inference,
        },
    )
    backup_progress(root, backup)
    print(f"COMPLETE {root / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
