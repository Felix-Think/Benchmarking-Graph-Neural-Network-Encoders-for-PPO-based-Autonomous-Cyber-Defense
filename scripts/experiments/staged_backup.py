"""Hash-verified generations of committed checkpoints for Colab recovery."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from time import monotonic, time_ns

from scripts.experiments.run_encoder_matrix import write_json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


class CheckpointBackup:
    def __init__(self, run_root, backup_root, jobs, source_sha256, interval=300):
        self.run_root = Path(run_root)
        self.backup_root = Path(backup_root) if backup_root else None
        self.jobs = jobs
        self.source_sha256 = source_sha256
        self.interval = interval
        self.last = -float("inf")
        self.seen = {}

    def __call__(self, force=False):
        if self.backup_root is None or (
            not force and monotonic() - self.last < self.interval
        ):
            return
        self.last = monotonic()
        import torch

        for job in self.jobs:
            directory = Path(job["directory"])
            checkpoint_path = directory / "latest_checkpoint.pt"
            config_path = directory / "config.json"
            if not checkpoint_path.is_file() or not config_path.is_file():
                continue
            with checkpoint_path.open("rb") as source:
                stat = os.fstat(source.fileno())
                identity = (stat.st_mtime_ns, stat.st_size)
                if self.seen.get(str(directory)) == identity:
                    continue
                payload = source.read()
            # Only project-owned checkpoints are loaded; never load foreign uploads.
            checkpoint = torch.load(BytesIO(payload), map_location="cpu")
            if not checkpoint.get("resume_committed"):
                raise RuntimeError(
                    f"Refusing uncommitted checkpoint: {checkpoint_path}"
                )
            config = config_path.read_bytes()
            hashes = {
                "latest_checkpoint.pt": digest(payload),
                "config.json": digest(config),
            }
            relative = directory.relative_to(self.run_root)
            generation = (
                self.backup_root
                / "recovery"
                / relative
                / (
                    f"step_{checkpoint['total_simulator_steps']}_{hashes['latest_checkpoint.pt'][:12]}"
                )
            )
            generation.mkdir(parents=True, exist_ok=True)
            if not (generation / "complete.json").is_file():
                atomic_bytes(generation / "latest_checkpoint.pt", payload)
                atomic_bytes(generation / "config.json", config)
                write_json(
                    generation / "complete.json",
                    {
                        "source_sha256": self.source_sha256,
                        "created_unix_ns": time_ns(),
                        "committed_ticks": checkpoint["total_simulator_steps"],
                        "relative_directory": str(relative),
                        "sha256": hashes,
                    },
                )
            self.seen[str(directory)] = identity
            print(
                f"BACKUP seed={job['seed']} committed_ticks={checkpoint['total_simulator_steps']}",
                flush=True,
            )


def mirror_metadata(run_root, backup_root):
    if backup_root is None:
        return
    backup_root = Path(backup_root)
    backup_root.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "source_snapshot.tar.gz", "working_changes.patch"):
        source = Path(run_root) / name
        destination = backup_root / name
        if not source.is_file():
            continue
        if destination.is_file():
            if digest(destination.read_bytes()) != digest(source.read_bytes()):
                raise RuntimeError(
                    f"Backup metadata differs; refusing overwrite: {destination}"
                )
        else:
            atomic_bytes(destination, source.read_bytes())


def restore_backup(backup_root, run_root):
    backup_root, run_root = Path(backup_root).resolve(), Path(run_root).resolve()
    if run_root.exists():
        raise FileExistsError(f"Restore requires a new local directory: {run_root}")
    manifest = json.loads((backup_root / "manifest.json").read_text())
    selected = []
    for cohort in manifest["cohorts"]:
        for job in cohort["jobs"]:
            relative = Path(job["relative_directory"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe checkpoint recovery path")
            candidates = []
            for marker in (backup_root / "recovery" / relative).glob(
                "step_*/complete.json"
            ):
                record = json.loads(marker.read_text())
                if record["source_sha256"] != manifest["source_sha256"]:
                    raise RuntimeError("Mixed source hashes in recovery generations")
                for name in ("latest_checkpoint.pt", "config.json"):
                    if (
                        digest((marker.parent / name).read_bytes())
                        != record["sha256"][name]
                    ):
                        raise RuntimeError(
                            f"Recovery checksum mismatch: {marker.parent / name}"
                        )
                candidates.append(
                    (
                        record["committed_ticks"],
                        record["created_unix_ns"],
                        marker.parent,
                    )
                )
            if candidates:
                selected.append((relative, max(candidates)[2]))
    run_root.mkdir(parents=True)
    for name in ("manifest.json", "source_snapshot.tar.gz", "working_changes.patch"):
        if (backup_root / name).is_file():
            shutil.copy2(backup_root / name, run_root / name)
    for relative, generation in selected:
        destination = run_root / relative
        destination.mkdir(parents=True, exist_ok=False)
        for name in ("config.json", "latest_checkpoint.pt"):
            shutil.copy2(generation / name, destination / name)
    if (backup_root / "stages").is_dir():
        shutil.copytree(backup_root / "stages", run_root / "stages")
    write_json(
        run_root / "restore_report.json",
        {
            "restored_seed_directories": [str(item[0]) for item in selected],
            "note": "Other jobs may not have started; committed histories are rebuilt by resume.",
        },
    )
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    selected = restore_backup(args.backup_dir, args.run_root)
    print(f"RESTORED {len(selected)} seed directories to {args.run_root}")


if __name__ == "__main__":
    main()
