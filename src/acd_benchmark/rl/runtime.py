"""Device boundaries for CPU simulation and the PPO learner."""

import copy
from time import perf_counter

import torch
from acd_benchmark.metrics.gpu_gate import gpu_region


def learner_device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("The benchmark supports CPU or CUDA learners")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select an NVIDIA GPU runtime. No CPU fallback.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index unavailable: {device.index}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def cpu_state_dict(policy, *, timing=None):
    with gpu_region(next(policy.parameters()).device) as region:
        started = perf_counter()
        state = {
            name: value.detach().cpu().clone()
            for name, value in policy.state_dict().items()
        }
        if timing is not None:
            timing.update(policy_sync_gpu_wait_seconds=region["wait_seconds"],
                          policy_sync_copy_seconds=perf_counter() - started)
        return state


def cpu_inference_policy(policy):
    return copy.deepcopy(policy).cpu().eval()
