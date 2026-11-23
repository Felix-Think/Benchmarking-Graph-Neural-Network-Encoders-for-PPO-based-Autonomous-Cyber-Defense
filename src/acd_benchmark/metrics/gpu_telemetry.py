"""Optional device-wide NVIDIA samples; never attribute board energy to a seed."""

import csv
import json
import math
import shutil
import subprocess
from threading import Event, Thread
from time import perf_counter


FIELDS = (
    "index",
    "uuid",
    "name",
    "driver_version",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
)


def parse_sample(line):
    fields = next(csv.reader([line]))
    if len(fields) != len(FIELDS):
        raise ValueError("Unexpected nvidia-smi field count")
    sample = dict(zip(FIELDS, (value.strip() for value in fields), strict=True))
    for key in FIELDS[4:]:
        try:
            sample[key] = float(sample[key])
            if not math.isfinite(sample[key]):
                sample[key] = None
        except ValueError:
            sample[key] = None
    return sample


class GPUTelemetry:
    def __init__(self, path, enabled=True, interval=1.0):
        self.path = path
        self.enabled = enabled
        self.interval = interval
        self.stop = Event()
        self.devices = {}
        self.errors = []
        self.thread = None

    def __enter__(self):
        if self.enabled and shutil.which("nvidia-smi"):
            self.started = perf_counter()
            self.thread = Thread(target=self._poll, daemon=True)
            self.thread.start()
        elif self.enabled:
            self.errors.append("nvidia-smi unavailable")
        return self

    def _poll(self):
        with self.path.open("x") as output:
            while not self.stop.is_set():
                try:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=" + ",".join(FIELDS),
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=True,
                    )
                    for line in result.stdout.splitlines():
                        sample = parse_sample(line)
                        elapsed = perf_counter() - self.started
                        output.write(
                            json.dumps({"elapsed_seconds": elapsed, **sample}) + "\n"
                        )
                        output.flush()
                        self.devices.setdefault(sample["uuid"], []).append(
                            (elapsed, sample)
                        )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    if len(self.errors) < 10:
                        self.errors.append(str(exc))
                self.stop.wait(self.interval)

    def __exit__(self, *args):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=7)

    def summary(self):
        devices = []
        for uuid, rows in self.devices.items():
            samples = [sample for _, sample in rows]

            def values(key):
                return [sample[key] for sample in samples if sample[key] is not None]

            utilization = values("utilization.gpu")
            memory_utilization = values("utilization.memory")
            memory = values("memory.used")
            power = values("power.draw")
            energy = 0.0
            covered_seconds = 0.0
            for (left_time, left), (right_time, right) in zip(rows, rows[1:]):
                if left["power.draw"] is not None and right["power.draw"] is not None:
                    seconds = right_time - left_time
                    energy += seconds * (left["power.draw"] + right["power.draw"]) / 2
                    covered_seconds += seconds
            devices.append(
                {
                    "uuid": uuid,
                    "name": samples[0]["name"],
                    "driver_version": samples[0]["driver_version"],
                    "sample_count": len(samples),
                    "gpu_utilization_mean_percent_sampled": sum(utilization)
                    / len(utilization)
                    if utilization
                    else None,
                    "gpu_utilization_peak_percent_sampled": max(utilization)
                    if utilization
                    else None,
                    "memory_utilization_mean_percent_sampled": sum(memory_utilization)
                    / len(memory_utilization)
                    if memory_utilization
                    else None,
                    "device_memory_peak_mib_sampled": max(memory) if memory else None,
                    "board_power_mean_watts_sampled": sum(power) / len(power)
                    if power
                    else None,
                    "board_energy_joules_sampled": energy if covered_seconds else None,
                    "energy_observation_seconds": covered_seconds,
                }
            )
        return {
            "scope": "whole_physical_device_all_processes_not_per_seed",
            "sample_interval_seconds": self.interval,
            "devices": devices,
            "errors": self.errors,
        }
