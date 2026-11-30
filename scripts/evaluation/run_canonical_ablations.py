"""Resumable A0--A3 evaluation of immutable final-budget canonical checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

from scripts.experiments.run_encoder_matrix import REPO, fingerprint, source_files

# Support the repository's uninstalled local .venv as well as packaged installs.
SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

ENCODERS = ("nodemlp", "gcn", "graphsage", "gin", "gat")
REGIMES = ("full", "mixed-q")
VARIANTS = ("A0_identity", "A1_zero_dynamic", "A2_shuffle_dynamic", "A3_no_neighbors")


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_jobs(source_stage, encoders, regimes, seeds, variants=VARIANTS):
    jobs = []
    for encoder in encoders:
        for regime in regimes:
            for seed in seeds:
                directory = source_stage / encoder / regime / f"seed_{seed}"
                for variant in variants:
                    if variant == "A3_no_neighbors" and encoder == "nodemlp":
                        continue
                    qs = (1.0, .25) if variant in ("A0_identity", "A3_no_neighbors") else (1.0,)
                    for q in qs:
                        job_id = f"{encoder}/{regime}/seed_{seed}/{variant}/q_{q:g}"
                        jobs.append(dict(id=job_id, encoder=encoder, train_regime=regime,
                                         training_seed=seed, variant=variant, q=q,
                                         checkpoint=str(directory / "checkpoint.pt"),
                                         config=str(directory / "config.json")))
    return jobs


def validate_sources(source_stage, jobs):
    """Verify original policy/environment code against the archived training copy."""
    bundle = source_stage.parent.parent
    archive_path = bundle / "source_snapshot.tar.gz"
    checked = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            if name.endswith(".py") and name.startswith(("src/", "CybORG/", "scripts/evaluation/")):
                path = REPO / name
                if not path.is_file() or archive.extractfile(member).read() != path.read_bytes():
                    raise ValueError(f"Archived training source differs: {name}")
                checked += 1
    if not checked:
        raise ValueError("No archived source files were verified")
    source_manifest = json.loads((bundle / "manifest.json").read_text())
    checkpoint_hashes, config_hashes = {}, {}
    for job in jobs:
        key = job["checkpoint"]
        if key not in checkpoint_hashes:
            path = Path(key)
            config_path = Path(job["config"])
            if not path.is_file() or not config_path.is_file():
                raise FileNotFoundError(path)
            config = json.loads(config_path.read_text())
            if config["encoder"] != job["encoder"] or config["train_regime"] != job["train_regime"] or config["seed"] != job["training_seed"]:
                raise ValueError(f"Checkpoint/config identity mismatch: {key}")
            if config.get("observation_condition", "full") != "full":
                raise ValueError("Ablation requires the unmodified canonical input condition")
            checkpoint_hashes[key] = sha256(path)
            config_hashes[str(config_path)] = sha256(config_path)
        job["checkpoint_sha256"] = checkpoint_hashes[key]
        job["config_sha256"] = config_hashes[job["config"]]
    return dict(archived_python_files_compared=checked,
                training_git_head=source_manifest["git_head"],
                training_source_sha256=source_manifest["source_sha256"],
                archived_source_tar_sha256=sha256(archive_path))


def initialize(args):
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise FileExistsError("Output exists; use --resume with the same protocol")
    stage = args.source_stage.resolve()
    protocol = dict(source_stage=str(stage), encoders=args.encoders,
                    train_regimes=args.regimes, training_seeds=args.training_seeds,
                    episodes=args.episodes, variants=args.variants,
                    environment_seed=args.eval_seed, action_seed=args.action_seed,
                    mask_seed=args.mask_seed, intervention_seed=args.intervention_seed,
                    evaluation_mode="stochastic", device="cpu", torch_threads=1,
                    action_seed_protocol="independent_per_episode_v1",
                    checkpoint_rule="final_budget_only", expected_training_ticks=301396,
                    shuffle_rule="fixed_per_agent_episode_within_subnet_derangement",
                    singleton_shuffle_rule="unchanged", dynamic_scope="DYNAMIC_NODE_FEATURES",
                    edge_scope="encoder_only_empty_propagation_edges_preserve_self_root",
                    interpretation="evaluation-time reliance; not train-from-scratch utility")
    paths = source_files()
    source_hash = fingerprint(paths)
    if (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["protocol"] != protocol or manifest["evaluation_source_sha256"] != source_hash:
            raise ValueError("Resume protocol/source differs from the frozen manifest")
        return manifest
    jobs = build_jobs(stage, args.encoders, args.regimes, args.training_seeds, args.variants)
    provenance = validate_sources(stage, jobs)
    from acd_benchmark.cyber.dynamic_host_observation_mask import DYNAMIC_NODE_FEATURES
    from acd_benchmark.cyber.observation_schema import FEATURE_INDEX
    from acd_benchmark.metrics.resources import runtime_metadata
    import torch
    torch.set_num_threads(1)
    manifest = dict(created_utc=now(), protocol=protocol, jobs=jobs,
                    expected_jobs=len(jobs), expected_episodes=len(jobs) * args.episodes,
                    evaluation_source_sha256=source_hash, training_provenance=provenance,
                    dynamic_feature_names=list(DYNAMIC_NODE_FEATURES),
                    dynamic_feature_indices=[FEATURE_INDEX[n] for n in DYNAMIC_NODE_FEATURES],
                    runtime=runtime_metadata("cpu"), original_artifacts_read_only=True)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(root / "evaluation_source_snapshot.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(REPO)))
    write_json(root / "manifest.json", manifest)
    write_json(root / "status.json", dict(status="prepared", updated_utc=now(),
                                          expected_episodes=manifest["expected_episodes"]))
    return manifest


def episode_path(root, job, index):
    return root / "runs" / job["id"] / "episodes" / f"episode_{index:03d}.json"


def valid_episode(root, job, index, manifest):
    path = episode_path(root, job, index)
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    expected = dict(job_id=job["id"], episode_index=index,
                    checkpoint_sha256=job["checkpoint_sha256"],
                    evaluation_source_sha256=manifest["evaluation_source_sha256"],
                    environment_seed=manifest["protocol"]["environment_seed"] + index,
                    action_seed=manifest["protocol"]["action_seed"] + index)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Stored episode identity differs: {path}")
    if record["result"]["episode_lengths"] != [499]:
        raise ValueError(f"Incomplete episode: {path}")
    return True


def aggregate_job(root, job, manifest):
    from acd_benchmark.metrics.agregate import aggregate_episodes
    records = [json.loads(episode_path(root, job, i).read_text())
               for i in range(manifest["protocol"]["episodes"])]
    returns, cyber, lengths, decisions = [], [], [], []
    actions = Counter()
    for record in records:
        result = record["result"]
        returns.extend(result["episode_returns"])
        cyber.extend(result["episode_cyber_metrics"])
        lengths.extend(result["episode_lengths"])
        decisions.extend(result["episode_policy_decisions"])
        actions.update(result["action_counts"])
    summary = dict(job=job, evaluation_source_sha256=manifest["evaluation_source_sha256"],
                   evaluation_episodes=len(returns), episode_returns=returns,
                   episode_lengths=lengths, episode_policy_decisions=decisions,
                   action_counts=dict(actions), metrics_summary=aggregate_episodes(returns, cyber),
                   episode_wall_seconds=sum(x["wall_seconds"] for x in records),
                   scope="complete_condition_all_requested_episodes")
    write_json(root / "runs" / job["id"] / "summary.json", summary)
    return summary


def worker(root, job_index):
    import torch
    from acd_benchmark.cyber.benchmark_env import make_benchmark_env
    from acd_benchmark.cyber.canonical_dynamic_ablation import CanonicalDynamicAblation
    from acd_benchmark.cyber.cc4_canonical_env import require_current_canonical_parser
    from acd_benchmark.cyber.dynamic_host_observation_mask import FixedBudgetDynamicHostMask
    from acd_benchmark.rl.policies.encoder_ablation import encoder_propagation
    from acd_benchmark.rl.policies.factory import build_policy
    from acd_benchmark.rl.ppo.evaluation import evaluate_policy_with_preserved_rng

    manifest = json.loads((root / "manifest.json").read_text())
    protocol = manifest["protocol"]
    job = manifest["jobs"][job_index]
    if fingerprint(source_files()) != manifest["evaluation_source_sha256"]:
        raise ValueError("Evaluation source changed while the queue was running")
    if sha256(Path(job["checkpoint"])) != job["checkpoint_sha256"] or sha256(Path(job["config"])) != job["config_sha256"]:
        raise ValueError("Source checkpoint/config changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    config = json.loads(Path(job["config"]).read_text())
    require_current_canonical_parser(config)
    policy = build_policy(config).cpu().eval()
    checkpoint = torch.load(job["checkpoint"], map_location="cpu")
    if checkpoint["total_simulator_steps"] != protocol["expected_training_ticks"]:
        raise ValueError("Not the declared final 300k checkpoint")
    policy.load_state_dict(checkpoint["policy_state_dict"])
    del checkpoint
    env = make_benchmark_env(config, seed=protocol["environment_seed"])
    transform = {"A1_zero_dynamic": "zero_dynamic", "A2_shuffle_dynamic": "shuffle_dynamic"}.get(job["variant"], "identity")
    dynamic = CanonicalDynamicAblation(env, transform=transform,
                                      intervention_seed=protocol["intervention_seed"])
    env = FixedBudgetDynamicHostMask(dynamic, retention=job["q"],
                                    mask_seed=protocol["mask_seed"], mask_process="persistent")
    for index in range(protocol["episodes"]):
        if valid_episode(root, job, index, manifest):
            continue
        started = time.perf_counter()
        with encoder_propagation(policy, no_neighbors=job["variant"] == "A3_no_neighbors"):
            result = evaluate_policy_with_preserved_rng(
                env, policy, episodes=1, seed=protocol["environment_seed"] + index,
                deterministic=False, action_seed=protocol["action_seed"] + index,
            )
        record = dict(job_id=job["id"], episode_index=index,
                      checkpoint_sha256=job["checkpoint_sha256"],
                      evaluation_source_sha256=manifest["evaluation_source_sha256"],
                      environment_seed=protocol["environment_seed"] + index,
                      action_seed=protocol["action_seed"] + index,
                      completed_utc=now(), wall_seconds=time.perf_counter() - started,
                      intervention_audit=dynamic.last_intervention_audit,
                      result=result.to_dict())
        if record["result"]["episode_lengths"] != [499]:
            raise ValueError("Unexpected final episode length")
        write_json(episode_path(root, job, index), record)
        print(f"EPISODE {job['id']} index={index} return={result.mean_return:.2f} seconds={record['wall_seconds']:.2f}", flush=True)
    aggregate_job(root, job, manifest)
    print(f"COMPLETED {job['id']}", flush=True)
    return 0


def summarize(root, manifest):
    import csv
    from acd_benchmark.metrics.agregate import _summary

    conditions = []
    for job in manifest["jobs"]:
        path = root / "runs" / job["id"] / "summary.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["evaluation_source_sha256"] != manifest["evaluation_source_sha256"]:
                raise ValueError(f"Condition source hash differs: {path}")
            row = {k: job[k] for k in ("encoder", "train_regime", "training_seed", "variant", "q")}
            row.update(evaluation_episodes=record["evaluation_episodes"])
            row.update({k: v["mean"] for k, v in record["metrics_summary"].items()})
            conditions.append(row)
    def export(name, rows):
        if not rows:
            return
        path = root / name
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    export("per_seed_conditions.csv", conditions)
    paired = []
    bases = {(x["encoder"], x["train_regime"], x["training_seed"], x["q"]): x
             for x in conditions if x["variant"] == "A0_identity"}
    for x in conditions:
        base = bases.get((x["encoder"], x["train_regime"], x["training_seed"], x["q"]))
        if x["variant"] == "A0_identity" or base is None:
            continue
        row = {k: x[k] for k in ("encoder", "train_regime", "training_seed", "variant", "q")}
        for metric in ("episode_return", "availability", "compromise_burden", "ot_recovery_recall"):
            row[f"delta_{metric}"] = x[metric] - base[metric] if x[metric] is not None and base[metric] is not None else None
        paired.append(row)
    export("per_seed_paired_deltas.csv", paired)
    groups = {}
    for row in paired:
        key = tuple(row[k] for k in ("encoder", "train_regime", "variant", "q"))
        groups.setdefault(key, []).append(row)
    results = []
    expected = len(manifest["protocol"]["training_seeds"])
    for (encoder, regime, variant, q), rows in groups.items():
        result = dict(encoder=encoder, train_regime=regime, variant=variant, q=q,
                      training_seeds=len(rows), expected_training_seeds=expected,
                      complete_seed_grid=len(rows) == expected,
                      direction="intervention minus paired A0 baseline")
        for metric in ("episode_return", "availability", "compromise_burden", "ot_recovery_recall"):
            stat = _summary([x[f"delta_{metric}"] for x in rows], sample_std=True)
            result.update({f"delta_{metric}_{k}": v for k, v in stat.items()})
        results.append(result)
    export("paired_summary.csv", results)
    write_json(root / "analysis_status.json", dict(updated_utc=now(),
               complete_conditions=len(conditions), expected_conditions=len(manifest["jobs"]),
               complete_paired_seed_rows=len(paired),
               all_complete=len(conditions) == len(manifest["jobs"]),
               warning="Partial seed grids are not final five-seed findings."))


def execute(root, manifest, workers):
    lock = (root / "coordinator.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = []
    for index, job in enumerate(manifest["jobs"]):
        done = all(valid_episode(root, job, i, manifest) for i in range(manifest["protocol"]["episodes"]))
        if done:
            aggregate_job(root, job, manifest)
        else:
            pending.append(index)
    active = {}
    stopped = False
    failed = None
    started = time.perf_counter()
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    last_progress = 0.0
    try:
        with ExitStack() as files:
            while pending or active:
                while pending and len(active) < workers and not stopped and failed is None:
                    index = pending.pop(0)
                    job = manifest["jobs"][index]
                    log = root / "runs" / job["id"] / "console.log"
                    log.parent.mkdir(parents=True, exist_ok=True)
                    output = files.enter_context(log.open("ab"))
                    child = subprocess.Popen([sys.executable, "-u", "-m", "scripts.evaluation.run_canonical_ablations",
                                              "--output", str(root), "--worker-task", str(index)],
                                             cwd=REPO, env=env, stdout=output, stderr=subprocess.STDOUT)
                    active[child.pid] = (child, index)
                    print(f"START {job['id']} pid={child.pid}", flush=True)
                for pid, (child, index) in list(active.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    del active[pid]
                    if code:
                        failed = dict(job_id=manifest["jobs"][index]["id"], exit_code=code)
                        print(f"FAILED {failed}", flush=True)
                    else:
                        print(f"DONE {manifest['jobs'][index]['id']}", flush=True)
                if stopped or failed is not None:
                    for child, _ in active.values():
                        child.terminate()
                    for child, _ in active.values():
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                    active.clear()
                    break
                elapsed = time.perf_counter()
                if elapsed - last_progress >= 30 or not (pending or active):
                    completed = len(list((root / "runs").glob("*/*/seed_*/*/q_*/episodes/episode_*.json")))
                    status = dict(status="running", pid=os.getpid(), updated_utc=now(),
                                  completed_episodes=completed, expected_episodes=manifest["expected_episodes"],
                                  active_jobs=[manifest["jobs"][i]["id"] for _, i in active.values()],
                                  pending_jobs=len(pending), workers=workers,
                                  current_session_wall_seconds=elapsed - started)
                    write_json(root / "status.json", status)
                    summarize(root, manifest)
                    print(f"PROGRESS episodes={completed}/{manifest['expected_episodes']} active={len(active)} pending={len(pending)}", flush=True)
                    last_progress = elapsed
                time.sleep(1)
    except BaseException as error:
        failed = dict(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        # Also reap workers after unexpected coordinator errors, not only SIGINT.
        for child, _ in active.values():
            if child.poll() is None:
                child.terminate()
        for child, _ in active.values():
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        summarize(root, manifest)
        completed = len(list((root / "runs").glob("*/*/seed_*/*/q_*/episodes/episode_*.json")))
        status = "failed" if failed else "stopped" if stopped else "completed"
        write_json(root / "status.json", dict(status=status, pid=os.getpid(), updated_utc=now(),
                   completed_episodes=completed, expected_episodes=manifest["expected_episodes"],
                   failed_job=failed, current_session_wall_seconds=time.perf_counter() - started))
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return 1 if failed else 130 if stopped else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    default = REPO / "results/300k/merged_final_stage/all5encoders_full_mixedq_5seeds_300to500_v1/stages/step_300000"
    p.add_argument("--source-stage", type=Path, default=default)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS))
    p.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    p.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 47)))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--eval-seed", type=int, default=70_000)
    p.add_argument("--action-seed", type=int, default=71_000)
    p.add_argument("--mask-seed", type=int, default=72_000)
    p.add_argument("--intervention-seed", type=int, default=73_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--background", action="store_true",
                   help="Start a durable coordinator and write coordinator.log")
    p.add_argument("--status", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--worker-task", type=int, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    root = args.output.resolve()
    if args.worker_task is not None:
        return worker(root, args.worker_task)
    if args.status or args.summarize:
        manifest = json.loads((root / "manifest.json").read_text())
        if args.summarize:
            summarize(root, manifest)
        print((root / "status.json").read_text())
        return 0
    if args.episodes <= 0 or args.workers <= 0:
        raise ValueError("episodes/workers must be positive")
    for values in (args.encoders, args.regimes, args.training_seeds, args.variants):
        if len(values) != len(set(values)):
            raise ValueError("Duplicate grid entries")
    if any(seed not in range(42, 47) for seed in args.training_seeds):
        raise ValueError("Only the recorded five training seeds are supported")
    manifest = initialize(args)
    print(f"PLAN jobs={len(manifest['jobs'])} episodes={manifest['expected_episodes']} workers={args.workers}", flush=True)
    if args.background:
        if not args.run:
            raise ValueError("--background requires --run")
        arguments = list(sys.argv[1:] if argv is None else argv)
        arguments.remove("--background")
        if "--resume" not in arguments:
            arguments.append("--resume")
        command = [sys.executable, "-u", "-m", "scripts.evaluation.run_canonical_ablations", *arguments]
        with (root / "coordinator.log").open("ab") as log:
            child = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        keep_awake_pid = None
        if sys.platform == "darwin" and Path("/usr/bin/caffeinate").is_file():
            awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(child.pid)],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
            keep_awake_pid = awake.pid
        write_json(root / "launch.json", dict(launched_utc=now(), pid=child.pid,
                   keep_awake_pid=keep_awake_pid, command=command,
                   note="Idle sleep inhibited while coordinator lives; closing laptop lid may still suspend execution."))
        print(f"BACKGROUND pid={child.pid} log={root / 'coordinator.log'}", flush=True)
        return 0
    return execute(root, manifest, args.workers) if args.run else 0


if __name__ == "__main__":
    raise SystemExit(main())
