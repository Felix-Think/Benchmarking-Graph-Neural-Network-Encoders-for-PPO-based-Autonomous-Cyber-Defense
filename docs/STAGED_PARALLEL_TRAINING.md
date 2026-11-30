# Five-seed 300k stage with optional continuation to 500k

Entry point: `notebooks/colab_five_seed_300k_resume_500k.ipynb`.
The notebook clones the full `main` branch from GitHub and checks out
its pinned `SOURCE_COMMIT`. No archive upload is required. Private repositories
use a read-only `GITHUB_TOKEN` from Colab Secrets, passed to Git through its
process environment without storing credentials in the remote URL or config.
Configuration: `configs/experiments/five_seed_staged_300to500_cuda.json`.
Source snapshots and hashes exclude generated build directories and package
`.egg-info` metadata, so installation artifacts do not alter the source identity.

The default matrix is NodeMLP, GCN, GraphSAGE, GIN and GAT, both Full and
mixed-q, with training seeds 42--46. There are 50 policies, processed as ten
sequential cohorts of five parallel seeds. The 300k stage alone requests
15 million training ticks, excluding validation/evaluation; multiple Colab
runtimes may be needed. The paper reports the 300k stage only.

## Stage semantics

The PPO final budget is **500,000 from initialization**. A separate operational
stop threshold pauses at a fully committed PPO update. It does not shorten
the rollout batch or change the learning configuration. At 499 ticks/episode
and four episodes/update:

| Requested stage | Actual committed ticks/seed | Episodes | PPO updates |
| --- | ---: | ---: | ---: |
| 300,000 | 301,396 | 604 | 151 |
| 500,000 | 500,497 | 1,003 | 251 |

Do not train with a 300k final budget and simply edit it to 500k: the last
300k rollout batch would differ from the continuous 500k schedule. Do not
load a milestone snapshot marked `resume_committed=False`. Continuation uses
`latest_checkpoint.pt`, retaining weights, Adam moments, RNG states, episode
counters, histories, compute counters and checkpoint-selection state.

The 100k/200k/300k/400k/500k milestone schedule, periodic validation, final
30-episode evaluation and the q grid are inherited from the controlled
benchmark configuration. The 300k stage has full final evaluation too, not
the one-episode smoke evaluation used in the 50k runtime pilot. Its final
evaluation happens after the committed checkpoint; resume restores that
checkpoint's RNG, so evaluation does not consume the continued training RNG.

## Resources and timings

At least 12 allowed Linux logical CPUs are required. Each seed's learner and
two CPU workers share a disjoint two-CPU affinity group; the coordinator and
telemetry use two other logical CPUs. This is not a physical-core guarantee
or a machine-wide exclusive reservation. GPU initialization, snapshots,
PPO updates and checkpoint tensor serialization share one local lock.

Additional compute fields separate CPU collection wall time (including IPC,
excluding the policy snapshot), policy-snapshot GPU-lock wait, snapshot copy
time, PPO GPU-lock wait and PPO execution wall time. CPU collection still
includes simulator work, CPU inference and worker/IPC overhead; it is not
pure simulator time. Checkpoint and evaluation GPU waits are not included in
the rollout-snapshot/PPO wait counters; total run time includes their effects.

Seed compute counters are cumulative over committed training segments.
Session counters start at the restored checkpoint. Cohort throughput uses
only ticks newly committed in the current session, not all historical ticks
divided by a short resumed session. Recovered sessions may have fewer seeds
still training while already-finished seeds repeat only final evaluation;
do not treat such timing as a fresh five-seed scaling experiment. Do not sum
overlapping seed wall times and call that GPU-hours or billing.

## Backup and reconnect

Training writes to local `/content` storage. Every five minutes and on
orderly cohort completion/interruption, committed checkpoint/config pairs
are copied to Drive as checksum-recorded generations. Completion markers
are written last. Checkpoint histories include the data needed to rebuild
logs after recovery; arbitrary uncommitted console output is not recovery
state. Abrupt runtime loss can lose work since the last completed backup.
Drive failures stop the coordinator instead of silently pretending backup
succeeded. Recovery generations are retained, so monitor Drive storage.

Finished stage cohorts are archived with hashes of all files before their
completion marker is written. Incomplete archive copies are preserved under
an `_incomplete_...` name rather than overwritten. Completed stage archives
are checked and skipped on resume. The 300k archive remains intact when
raw run outputs are rolled forward to 500k; output rollback/discard folders
also preserve unsuccessful attempts for audit.

Keep `RUN_TAG`, `SOURCE_COMMIT`, encoders, regimes, seeds and learning
settings unchanged. On a new runtime, the notebook restores verified
generations from Drive into the same local run path. It then resumes each
started seed, starts jobs that never began, and skips archived cohorts.
Only run one Colab runtime per RUN_TAG; the local OS lock prevents duplicate
coordinators on one VM, not races between independent VMs sharing Drive.

Resume checks source and configuration hashes, Torch/PyG/CUDA versions and
CPU/GPU hardware metadata. A different GPU type or CPU count is rejected
to prevent silently pooling timing hardware. GPU floating-point execution
is not promised to be bitwise reproducible across runtimes. The notebook
checks GPU availability and the allowed logical CPU count only; CUDA smoke
tests and pytest are intentionally not run automatically.

## Extending after review

The default notebook stops at 300k. Review returns across q, operational
metrics and GPU wait/memory before setting
`APPROVE_EXTENSION_TO_500K = True` and running the optional extension cell.
All configured initial cohorts must finish; all five seeds continue together.
No optimizer reset or new random initialization is performed. The same
training seeds observed at two budgets are not ten independent replications.

CLI equivalents, from the locked environment at the original training commit
`64daf9ff389cbdb93560a66cbf45cfcf3b3faa71`:

```sh
uv run --no-sync python -u -m scripts.experiments.run_parallel_staged \
  --stage-ticks 300000 --run-root /content/acd_staged_runs/RUN_TAG \
  --backup-dir /content/drive/MyDrive/ACD_staged_runs/RUN_TAG --run

uv run --no-sync python -u -m scripts.experiments.run_parallel_staged \
  --stage-ticks 500000 --resume --approve-extension \
  --run-root /content/acd_staged_runs/RUN_TAG \
  --backup-dir /content/drive/MyDrive/ACD_staged_runs/RUN_TAG --run
```

Testing CPU execution with `--device cpu --no-bind-cpus` is explicit and
does not validate L4 GPU queue latency or the 12-CPU affinity layout.
