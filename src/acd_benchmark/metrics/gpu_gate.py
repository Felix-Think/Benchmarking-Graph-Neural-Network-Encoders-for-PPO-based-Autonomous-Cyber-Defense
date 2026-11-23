"""Opt-in, process-shared CUDA gate on a local filesystem, never Drive FUSE."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from threading import local
from time import perf_counter

import torch


_held = local()


@contextmanager
def gpu_region(device):
    """Serialize participating processes; nested regions do not reacquire flock."""
    device = torch.device(device)
    path = os.environ.get("ACD_GPU_LOCK_PATH") if device.type == "cuda" else None
    if not path:
        yield {"enabled": False, "wait_seconds": 0.0}
        return
    path = str(Path(path).resolve())
    held = getattr(_held, "paths", set())
    if path in held:
        yield {"enabled": True, "wait_seconds": 0.0}
        return
    started = perf_counter()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wait_seconds = perf_counter() - started
        _held.paths = held | {path}
        try:
            yield {"enabled": True, "wait_seconds": wait_seconds}
        finally:
            try:
                torch.cuda.synchronize(device)
            finally:
                _held.paths = held
                fcntl.flock(lock, fcntl.LOCK_UN)
