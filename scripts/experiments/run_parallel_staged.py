"""Five-seed cohorts with a planned 500k budget, committed stage pauses and recovery."""

import argparse
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import tarfile
import tempfile
from time import perf_counter, time_ns

from scripts.experiments.run_encoder_matrix import (
    REPO,
    fingerprint,
    source_files,
    write_json,
)
from scripts.experiments.pilot_compute import ENCODERS, run_cohort, write_csv
from scripts.experiments.staged_backup import CheckpointBackup, mirror_metadata


@contextmanager
def experiment_lock(root):
    name = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:24]
    with (Path(tempfile.gettempdir()) / f"acd-staged-{name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Another coordinator is already using this run root"
            ) from None
        yield


def expected_stage_ticks(stage, final, episode_steps, episodes_per_update):
    ticks = episode_steps - 1
    if not 0 < stage <= final or ticks <= 0 or episodes_per_update <= 0:
        raise ValueError("Invalid stage, final budget or episode grouping")
    episodes = min(
        math.ceil(final / ticks),
        math.ceil(stage / (ticks * episodes_per_update)) * episodes_per_update,
    )
    return episodes * ticks


def configuration(args):
    profile = json.loads(args.config.read_text())
    base = json.loads((REPO / profile["base_config"]).read_text())["training"]
    training = {**base, **profile.get("training_overrides", {})}
    if args.device:
        training["device"] = args.device
    encoders = args.encoders or profile["encoders"]
    regimes = args.train_regimes or profile["train_regimes"]
    if not set(encoders) <= set(ENCODERS) or not set(regimes) <= {"full", "mixed-q"}:
        raise ValueError("Unsupported encoder or training regime")
    if len(set(encoders)) != len(encoders) or len(set(regimes)) != len(regimes):
        raise ValueError("Duplicate encoders or regimes")
    seeds = profile["seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("The staged experiment requires five unique seeds")
    if profile["checkpoint_backup_seconds"] <= 0:
        raise ValueError("Checkpoint backup interval must be positive")
    return {
        **profile,
        "encoders": encoders,
        "train_regimes": regimes,
        "training": training,
    }


def build_cohorts(config, root, stage, allocation=None):
    cohorts = []
    for encoder in config["encoders"]:
        for regime in config["train_regimes"]:
            base = root / "runs" / encoder / regime
            jobs = []
            for seed in config["seeds"]:
                settings = {
                    **config["training"],
                    "encoder": encoder,
                    "train_regime": regime,
                    "seed": seed,
                    "run_dir": str(base),
                    "stop_after_simulator_steps": stage,
                }
                arguments = []
                for name, value in settings.items():
                    flag = "--" + name.replace("_", "-")
                    if isinstance(value, bool):
                        if value:
                            arguments.append(flag)
                    elif isinstance(value, list):
                        if value:
                            arguments.extend([flag, *map(str, value)])
                    else:
                        arguments.extend([flag, str(value)])
                directory = base / f"seed_{seed}"
                job = {
                    "seed": seed,
                    "directory": str(directory),
                    "arguments": arguments,
                    "relative_directory": str(directory.relative_to(root)),
                }
                if allocation:
                    job["cpu_ids"] = allocation["seed_cpu_ids"][str(seed)]
                jobs.append(job)
            cohorts.append(
                {
                    "encoder": encoder,
                    "train_regime": regime,
                    "concurrency": 5,
                    "directory": str(base),
                    "jobs": jobs,
                }
            )
    return cohorts


def stage_directory(root, stage, cohort):
    return (
        root / "stages" / f"step_{stage}" / cohort["encoder"] / cohort["train_regime"]
    )


def validated_stage(directory, source_hash):
    marker = directory / "complete.json"
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text())
    if record["source_sha256"] != source_hash:
        raise RuntimeError("Stage archive uses different source")
    for name, expected in record["sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Stage archive checksum mismatch: {directory / name}")
    return json.loads((directory / "cohort_summary.json").read_text())


def archive_stage(cohort, destination, source_hash):
    if destination.exists():
        destination.rename(
            destination.with_name(destination.name + f"_incomplete_{time_ns()}")
        )
    shutil.copytree(cohort["directory"], destination)
    hashes = {
        str(path.relative_to(destination)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in destination.rglob("*")
        if path.is_file()
    }
    write_json(
        destination / "complete.json", {"source_sha256": source_hash, "sha256": hashes}
    )


def mirror_stage(directory, root, backup):
    if backup is None:
        return
    target = backup / directory.relative_to(root)
    if target.exists():
        if (target / "complete.json").is_file():
            if (target / "complete.json").read_bytes() != (
                directory / "complete.json"
            ).read_bytes():
                raise RuntimeError(f"Different stage already backed up: {target}")
            return
        target.rename(target.with_name(target.name + f"_incomplete_{time_ns()}"))
    # The completion marker is copied last; an incomplete cloud copy is not accepted.
    target.mkdir(parents=True)
    for path in directory.rglob("*"):
        if path.is_file() and path.name != "complete.json":
            dest = target / path.relative_to(directory)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    shutil.copy2(directory / "complete.json", target / "complete.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs/experiments/five_seed_staged_300to500_cuda.json",
    )
    parser.add_argument("--encoders", choices=ENCODERS, nargs="+")
    parser.add_argument("--train-regimes", choices=("full", "mixed-q"), nargs="+")
    parser.add_argument("--stage-ticks", type=int, default=300000)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-bind-cpus", action="store_true")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--approve-extension", action="store_true")
    parser.add_argument(
        "--gpu-lock-path",
        type=Path,
        default=Path(tempfile.gettempdir()) / "acd-staged-cuda.lock",
    )
    parser.add_argument("--progress-interval-seconds", type=float, default=30)
    parser.add_argument("--compute-units-per-hour", type=float)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    config = configuration(args)
    args.device = config["training"]["device"]
    root = args.run_root.resolve()
    backup = args.backup_dir.resolve() if args.backup_dir else None
    final = config["training"]["total_simulator_steps"]
    expected = expected_stage_ticks(
        args.stage_ticks,
        final,
        config["training"]["episode_steps"],
        config["training"]["episodes_per_update"],
    )
    if args.progress_interval_seconds <= 0:
        parser.error("Progress interval must be positive")
    if backup and (
        backup == root or backup.is_relative_to(root) or root.is_relative_to(backup)
    ):
        parser.error("Run and backup directories must be separate")
    allocation = None
    if config["bind_cpus"] and not args.no_bind_cpus:
        from acd_benchmark.metrics.cpu_affinity import (
            allocate_cpu_groups,
            available_cpu_ids,
        )

        if config["cpus_per_seed"] < config["training"]["rollout_workers"]:
            parser.error("Not enough logical CPUs per seed")
        allocation = allocate_cpu_groups(
            available_cpu_ids(),
            config["seeds"],
            config["cpus_per_seed"],
            config["reserve_cpus"],
        )
        print("CPU ALLOCATION " + json.dumps(allocation), flush=True)
    cohorts = build_cohorts(config, root, args.stage_ticks, allocation)
    digest = fingerprint(source_files())
    existing = None
    if args.resume:
        existing = json.loads((root / "manifest.json").read_text())
        if existing["source_sha256"] != digest or existing["config"] != config:
            raise RuntimeError(
                "Resume requires the identical source and planned configuration"
            )
        if args.stage_ticks > config["initial_stage_ticks"]:
            if not args.approve_extension:
                raise RuntimeError("Extension requires explicit --approve-extension")
            for cohort in cohorts:
                if (
                    validated_stage(
                        stage_directory(root, config["initial_stage_ticks"], cohort),
                        digest,
                    )
                    is None
                ):
                    raise RuntimeError(
                        "Every seed/cell must finish the initial stage before extension"
                    )
    elif args.stage_ticks != config["initial_stage_ticks"]:
        raise RuntimeError(
            "A new experiment must start at its configured initial stage"
        )
    print(
        f"STAGED TRAINING: {len(cohorts)} cells x 5 seeds; stage={args.stage_ticks}; "
        f"actual boundary={expected}; planned final={final}; resume={args.resume}",
        flush=True,
    )
    if not args.run:
        print("Preview only; add --run to execute.")
        return 0
    from acd_benchmark.metrics.cpu_affinity import coordinator_affinity

    previous_handler = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with experiment_lock(root), coordinator_affinity(
            allocation["coordinator_cpu_ids"] if allocation else None
        ):
            return execute(
                args,
                config,
                root,
                backup,
                cohorts,
                allocation,
                digest,
                existing,
                expected,
            )
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def execute(
    args, config, root, backup, cohorts, allocation, digest, existing, expected
):
    from acd_benchmark.metrics.resources import runtime_metadata
    from acd_benchmark.rl.runtime import learner_device

    metadata = runtime_metadata(learner_device(args.device))
    if existing:
        for key in (
            "gpu_name",
            "gpu_compute_capability",
            "gpu_total_memory_bytes",
            "torch",
            "torch_geometric",
            "cuda_runtime",
            "logical_cpus",
        ):
            if existing["compute_metadata"].get(key) != metadata.get(key):
                raise RuntimeError(
                    f"Hardware/software changed at resume: {key}; do not mix timing hardware"
                )
    else:
        root.mkdir(parents=True, exist_ok=False)
        if backup and (backup / "manifest.json").exists():
            raise FileExistsError(
                "Backup already has an experiment; restore it and use --resume"
            )
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
        )
        write_json(
            root / "manifest.json",
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": digest,
                "git_head": git.stdout.strip() if git.returncode == 0 else None,
                "config": config,
                "compute_metadata": metadata,
                "cpu_allocation": allocation,
                "cohorts": cohorts,
                "protocol": "planned_final_budget_committed_stage_pause_v1",
            },
        )
        with tarfile.open(root / "source_snapshot.tar.gz", "w:gz") as archive:
            for path in source_files():
                archive.add(path, arcname=path.relative_to(REPO))
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, capture_output=True)
        (root / "working_changes.patch").write_bytes(diff.stdout)
    mirror_metadata(root, backup)
    session = root / "sessions" / str(time_ns())
    session.mkdir(parents=True)
    write_json(
        session / "session.json",
        {
            "stage_ticks": args.stage_ticks,
            "resume": args.resume,
            "compute_metadata": metadata,
            "cpu_allocation": allocation,
        },
    )
    started = perf_counter()
    summaries = []
    try:
        for cohort in cohorts:
            if fingerprint(source_files()) != digest:
                raise RuntimeError("Source changed during training")
            archive = stage_directory(root, args.stage_ticks, cohort)
            completed = validated_stage(archive, digest)
            if completed is not None:
                summaries.append(completed)
                print(f"SKIP archived stage {archive}", flush=True)
                mirror_stage(archive, root, backup)
                continue
            callback = CheckpointBackup(
                root,
                backup,
                cohort["jobs"],
                digest,
                config["checkpoint_backup_seconds"],
            )
            summary = run_cohort(
                cohort, args, resume=args.resume, checkpoint_backup=callback
            )
            for run in summary["runs"]:
                if run["actual_ticks"] != expected:
                    raise RuntimeError(
                        f"Unexpected stage boundary for seed {run['seed']}"
                    )
                run["planned_final_ticks"] = final = config["training"][
                    "total_simulator_steps"
                ]
                run["requested_stage_ticks"] = args.stage_ticks
                run["requested_ticks"] = final
            summary["train_regime"] = cohort["train_regime"]
            summary["stage_requested_ticks"] = args.stage_ticks
            write_json(Path(cohort["directory"]) / "cohort_summary.json", summary)
            archive_stage(cohort, archive, digest)
            mirror_stage(archive, root, backup)
            summaries.append(summary)
        report = {
            "status": "completed",
            "stage_requested_ticks": args.stage_ticks,
            "expected_actual_ticks_per_seed": expected,
            "planned_final_ticks": config["training"]["total_simulator_steps"],
            "current_session_wall_seconds": perf_counter() - started,
            "scope": "Seed compute counters are cumulative; cohort throughput uses current-session committed ticks.",
            "cohorts": summaries,
        }
        write_json(session / "summary.json", report)
        write_json(root / f"stage_{args.stage_ticks}_summary.json", report)
        write_csv(
            root / f"stage_{args.stage_ticks}_runs.csv",
            [row for cohort in summaries for row in cohort["runs"]],
        )
        if backup:
            shutil.copy2(root / f"stage_{args.stage_ticks}_summary.json", backup)
            shutil.copy2(root / f"stage_{args.stage_ticks}_runs.csv", backup)
    except BaseException as exc:
        write_json(
            session / "summary.json",
            {
                "status": "interrupted_or_failed",
                "error": repr(exc),
                "cohorts": summaries,
            },
        )
        raise
    print(
        f"STAGE COMPLETE: {root / f'stage_{args.stage_ticks}_summary.json'}", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
