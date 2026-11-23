"""Run five CPU seeds in-process, with a system RAM/swap safety guard."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, sleep

import psutil

from scripts.experiments.run_encoder_matrix import REPO, write_json


def command_for(root, ticks):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.experiments.pilot_compute",
        "--encoders",
        "gcn",
        "--seeds",
        "42",
        "43",
        "44",
        "45",
        "46",
        "--concurrency",
        "5",
        "--device",
        "cpu",
        "--rollout-workers",
        "1",
        "--total-simulator-steps",
        str(ticks),
        "--inference-repeats",
        "100",
        "--run-root",
        str(root / "pilot"),
        "--run",
    ]


def pressure_reason(available, swap_growth, min_available, max_swap_growth):
    if available < min_available:
        return "available_ram_below_limit"
    if swap_growth > max_swap_growth:
        return "system_swap_growth_above_limit"
    return None


def stop_pilot(process):
    if process.poll() is not None:
        return
    # SIGINT lets the coordinator terminate only its own seed process groups.
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        descendants = psutil.Process(process.pid).children(recursive=True)
        for child in reversed(descendants):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        _, alive = psutil.wait_procs(descendants, timeout=10)
        for child in alive:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.wait(timeout=10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--total-simulator-steps", type=int, default=50000)
    parser.add_argument("--min-available-ram-gib", type=float, default=0.5)
    parser.add_argument("--max-swap-growth-gib", type=float, default=2.0)
    parser.add_argument("--memory-grace-seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    if any(
        value <= 0
        for value in (
            args.total_simulator_steps,
            args.min_available_ram_gib,
            args.max_swap_growth_gib,
            args.memory_grace_seconds,
        )
    ):
        parser.error("Budget and safety thresholds must be positive")
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    baseline_swap = psutil.swap_memory().used
    started = perf_counter()
    metadata = {
        "purpose": "local_cpu_execution_not_L4_scaling_evidence",
        "seeds": [42, 43, 44, 45, 46],
        "encoder": "gcn",
        "device": "cpu",
        "rollout_workers": 1,
        "rollout_execution": "inside_each_learner_process",
        "torch_threads_per_seed": 1,
        "requested_ticks_per_seed": args.total_simulator_steps,
        "logical_cpus": psutil.cpu_count(),
        "system_ram_bytes": psutil.virtual_memory().total,
        "initial_available_ram_bytes": psutil.virtual_memory().available,
        "initial_system_swap_bytes": baseline_swap,
        "guard_note": "System-wide safety readings, not per-seed memory attribution",
        "safety_thresholds": vars(args) | {"run_root": str(root)},
    }
    write_json(root / "local_execution.json", {"status": "running", **metadata})
    command = command_for(root, args.total_simulator_steps)
    print("LOCAL CPU COMMAND " + " ".join(command), flush=True)
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True)
    alarm_started = None
    reason = None
    minimum_available = metadata["initial_available_ram_bytes"]
    peak_swap_growth = 0
    last_progress = started
    try:
        with (root / "system_memory_samples.jsonl").open("x") as log:
            while process.poll() is None:
                now = perf_counter()
                memory = psutil.virtual_memory()
                growth = max(0, psutil.swap_memory().used - baseline_swap)
                minimum_available = min(minimum_available, memory.available)
                peak_swap_growth = max(peak_swap_growth, growth)
                current_reason = pressure_reason(
                    memory.available,
                    growth,
                    args.min_available_ram_gib * 2**30,
                    args.max_swap_growth_gib * 2**30,
                )
                log.write(
                    json.dumps(
                        {
                            "elapsed_seconds": now - started,
                            "available_ram_bytes": memory.available,
                            "system_swap_growth_bytes": growth,
                            "pressure_reason": current_reason,
                        }
                    )
                    + "\n"
                )
                log.flush()
                if current_reason:
                    alarm_started = now if alarm_started is None else alarm_started
                    if now - alarm_started >= args.memory_grace_seconds:
                        reason = current_reason
                        print(
                            f"MEMORY GUARD STOP: {reason}; preserving committed checkpoints",
                            flush=True,
                        )
                        stop_pilot(process)
                        break
                else:
                    alarm_started = None
                if now - last_progress >= 30:
                    print(
                        f"SYSTEM available_ram_gib={memory.available / 2**30:.2f} swap_growth_gib={growth / 2**30:.2f}",
                        flush=True,
                    )
                    last_progress = now
                sleep(2)
        code = process.wait()
    except BaseException:
        stop_pilot(process)
        write_json(root / "local_execution.json", {"status": "interrupted", **metadata})
        raise
    status = (
        "completed"
        if code == 0 and reason is None
        else "stopped_by_memory_guard"
        if reason
        else "failed"
    )
    write_json(
        root / "local_execution.json",
        {
            **metadata,
            "status": status,
            "exit_code": code,
            "stop_reason": reason,
            "elapsed_seconds": perf_counter() - started,
            "minimum_available_ram_bytes": minimum_available,
            "peak_system_swap_growth_bytes": peak_swap_growth,
        },
    )
    print(f"LOCAL CPU RESULT status={status} output={root}", flush=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
