"""Linux logical-CPU allocation for independent training process groups."""

from contextlib import contextmanager
import json
import os


def available_cpu_ids():
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError(
            "CPU binding requires Linux sched_getaffinity/sched_setaffinity"
        )
    return sorted(os.sched_getaffinity(0))


def allocate_cpu_groups(cpu_ids, seeds, cpus_per_seed=2, reserve_cpus=2):
    cpus = sorted(set(cpu_ids))
    if cpus_per_seed <= 0 or reserve_cpus <= 0:
        raise ValueError("CPU group size and coordinator reservation must be positive")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Nonempty unique seed list required")
    needed = len(seeds) * cpus_per_seed + reserve_cpus
    if len(cpus) < needed:
        raise RuntimeError(
            f"Need {needed} allowed logical CPUs, received {len(cpus)}: {cpus}"
        )
    groups = {
        str(seed): cpus[index * cpus_per_seed : (index + 1) * cpus_per_seed]
        for index, seed in enumerate(seeds)
    }
    return {
        "protocol": "linux_disjoint_seed_process_groups_v1",
        "available_cpu_ids": cpus,
        "seed_cpu_ids": groups,
        "coordinator_cpu_ids": cpus[-reserve_cpus:],
        "unassigned_cpu_ids": cpus[len(seeds) * cpus_per_seed : -reserve_cpus],
        "note": "Logical CPU affinity, not physical-core or machine-wide exclusive reservation",
    }


def set_cpu_affinity(cpu_ids):
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("CPU binding requires Linux sched_setaffinity")
    requested = set(cpu_ids)
    if not requested:
        raise ValueError("CPU affinity must not be empty")
    # A child can expand its inherited affinity within the VM's allowed cpuset.
    os.sched_setaffinity(0, requested)
    actual = set(os.sched_getaffinity(0))
    if actual != requested:
        raise RuntimeError(
            f"CPU binding incomplete: requested={sorted(requested)}, actual={sorted(actual)}"
        )
    return sorted(actual)


def apply_cpu_affinity_from_env():
    value = os.environ.get("ACD_CPU_AFFINITY")
    if value is None:
        return None
    cpus = json.loads(value)
    if not isinstance(cpus, list) or any(
        type(cpu) is not int or cpu < 0 for cpu in cpus
    ):
        raise ValueError("ACD_CPU_AFFINITY must be a JSON list of nonnegative CPU IDs")
    return set_cpu_affinity(cpus)


@contextmanager
def coordinator_affinity(cpu_ids):
    if cpu_ids is None:
        yield
        return
    previous = available_cpu_ids()
    try:
        set_cpu_affinity(cpu_ids)
        yield
    finally:
        set_cpu_affinity(previous)
