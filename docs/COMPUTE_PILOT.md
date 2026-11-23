# 10,000-tick compute pilot

This is a runtime qualification, not a completed five-seed learning benchmark.
The existing 500k experiment configuration and old results are not overwritten.

## Five-seed 50k configuration

Use `notebooks/colab_five_seed_parallel_50k.ipynb` with the matching archive
`acd_five_seed_parallel_50k_source.tar.gz`. Its configuration is
`configs/experiments/five_seed_parallel_pilot_50k.json`.

- 50,000 requested simulator ticks per seed, seeds 42--46, mixed-q.
- All five encoders are included. Cohorts run one encoder at a time, with
  at most five learner processes, not 25 simultaneous learner processes.
- Each seed gets a disjoint group of two allowed Linux logical CPUs for
  both its learner and its two episode workers. Threads/workers inherit this
  group; individual workers are not each pinned to one fixed CPU.
- Two other logical CPUs are used by the coordinator and telemetry. This
  is affinity for participating processes, not a machine-wide exclusive
  reservation. Other notebook/kernel/system tasks can still interfere.
- IDs come from `sched_getaffinity`, not assumptions about numbering or
  physical cores. Fewer than 12 allowed CPUs fails before creating a run.
  Non-Linux CPU binding is rejected rather than silently ignored.
- The seed bootstrap binds CPUs before importing Torch. The coordinator
  also binds before its heavy imports; its original affinity is restored
  on exit. The actual map and each learner's affinity are recorded.
- One seed-42 reference precedes each five-seed cohort by default. This is
  30 runs / 1,500,000 nominal ticks total. Setting the notebook variable
  `RUN_SINGLE_SEED_REFERENCE = False` runs only the five-seed cohorts:
  25 runs / 1,250,000 nominal ticks, without the scaling reference.
- Whole episodes give 50,399 actual ticks, 101 episodes and 26 updates per
  run under the unchanged four-episode PPO update rule.
- GPU coordination, metrics and per-cohort Drive backup use the protocol
  below. A progress heartbeat is printed every 30 seconds by default.
- This notebook stops after the pilot. It never automatically starts
  500k training. Check completion, all actual CPU groups, aggregate
  throughput, GPU wait and RAM/VRAM before deciding on longer training.

The older 10k notebook and configuration remain available unchanged. CPU
unit tests do not establish that the bound five-seed L4 pilot has passed;
that still requires running the new notebook on Colab.

## Run

From the repository root, using its locked Python 3.10 environment:

```sh
uv run --no-sync python -m scripts.experiments.pilot_compute \
  --run-root /content/acd_compute_pilot/first_l4
```

The default is a preview. Add `--run` to execute. Defaults include NodeMLP,
GCN, GraphSAGE, GIN and GAT, mixed-q, two CPU rollout workers per learner,
one Torch/BLAS thread per process, and concurrency levels 1 and 5. Each
encoder has one seed-42 reference and one group with seeds 42--46. Thus the
default pilot has **30 runs, 10,000 requested ticks each**, not 10,000 ticks
for the entire campaign. Set `--encoders gcn` for the first six-run test.
Full can be tested separately with `--train-regime full` and a new run root.

```sh
uv run --no-sync python -u -m scripts.experiments.pilot_compute \
  --encoders gcn --concurrency 1 5 --total-simulator-steps 10000 \
  --run-root /content/acd_compute_pilot/gcn_l4 --run
```

The horizon remains 500, with 499 actual simulator ticks per complete episode.
The 10k request therefore completes **10,479 ticks, 21 episodes and 6 PPO
updates per run** under the current whole-episode budget rule. PPO settings,
four episodes/update, action-seed protocol and encoder heads are unchanged.
Periodic validation and intermediate milestones are disabled for this pilot.
One final greedy and one stochastic CPU episode are retained as smoke tests;
their time is separate from training. Six updates are only a short probe,
not evidence of sustained speed, convergence or robust encoder rankings.

Each output root must be new. There is no automatic resume or overwrite.
Use `--device cpu` explicitly for local checks; CUDA never silently falls back
to CPU. Hardware differences must not be presented as encoder differences.

The notebook `notebooks/colab_compute_pilot.ipynb` loads the packaged source,
installs locked dependencies and runs real-CUDA smoke tests before training.
Use a fresh extraction, not a source checkout used by an active experiment.
Train on local `/content` storage. Optional `--backup-dir` copies completed
cohorts to a new Drive directory outside cohort timing. A terminated runtime
can still lose an unfinished cohort. Campaign time includes earlier backups;
the final backup after the final report is not included in campaign time.

## Encoders

All five policies use the existing structured action heads and 64D node
embeddings. Defaults are selected by parameter budget, not pilot reward:

| Encoder | Encoder parameters | Whole-policy parameters |
| --- | ---: | ---: |
| NodeMLP | 18,496 | 119,881 |
| GCN | 18,496 | 119,881 |
| GraphSAGE | 18,432 | 119,817 |
| GIN | 17,602 | 118,987 |
| GAT | 18,880 | 120,265 |

GIN uses two sum-aggregation GINConv layers, each with a two-linear-layer MLP
and learned epsilon. Its widths are 79 -> 64 -> 64, with 64-unit internal MLPs.
Self-loop edges are removed because GIN already includes its explicit self
term. GAT uses four 32D heads (128D concatenated hidden width), followed by a
single 64D output head. Attention dropout is zero; GAT manages its self-loops.
Both use ReLU after each graph layer, the same structural/membership edge
builder and no extra communication/firewall edge attributes in the encoder.
GAT uses GATConv, not GATv2Conv. No claims from their unrun 500k benchmarks
are added to the manuscript. Official implementations:

- https://pytorch-geometric.readthedocs.io/en/2.5.0/generated/torch_geometric.nn.conv.GINConv.html
- https://pytorch-geometric.readthedocs.io/en/2.5.0/generated/torch_geometric.nn.conv.GATConv.html

## GPU coordination

Each seed has its own policy, optimizer, RNG and CPU episode workers. The
pilot exports one shared `ACD_GPU_LOCK_PATH` on local storage. Participating
processes serialize PPO updates, GPU model initialization, policy snapshots
and checkpoint tensor serialization. GPU work is synchronized before unlock.
CPU rollouts remain concurrent; rollout grouping and learning budgets are
not changed. Learners and workers each have isolated PyG generation caches.

The lock coordinates this code only. It cannot prevent unrelated notebooks,
GPU processes or CPU/IO contention. It is not hardware GPU partitioning or
NVIDIA MPS. CUDA initialization, scheduler overhead and shared CPU activity
still affect timings. Do not run ablations during the measurement campaign.

## Metrics and scope

- `manifest.json`: source hash/snapshot, Git head and working diff, complete
  job plan, software/hardware metadata, seed controls and pilot caveats.
- `runs.csv`: requested/actual ticks, episodes, decisions, PPO and optimizer
  steps, KL early stops, parameters, process/training/evaluation times,
  rollout time, PPO time excluding update-queue wait, update-queue wait,
  ticks/s, decisions/s, CPU-seconds/utilization, sampled process-tree RSS,
  process-local CUDA allocated/reserved peaks and resource-read errors.
- `ppo_ms_per_update_after_first` excludes the first update, which can include
  lazy optimizer and CUDA setup; the inclusive time is also retained. These
  are whole PPO-update costs, not encoder-only latency or pure kernel time.
- `cohorts.csv`: elapsed time for the whole group, aggregate throughput,
  training-window throughput, group RSS/CPU-seconds, runtime-hours and
  optional compute-unit estimates. Overlapping seed wall times are never
  summed and called GPU-hours or Colab cost. The group training window spans
  the earliest training start to latest finish on the same host.
- `summary.json` / each `cohort_summary.json`: all metrics and nested detail.
- `gpu_samples.jsonl`: roughly one-second NVIDIA device-wide utilization,
  memory utilization, used/total VRAM and board power, when supported.
  `gpu_telemetry` reports sampled peaks/means and trapezoidal energy over the
  observed sample interval only. This includes all users of the physical
  device; it is neither per-seed energy nor CPU/system energy.
- Checkpoints, full training histories, configurations and final smoke-test
  results are preserved in each seed directory.
- `inference_cpu.json` / `inference_cpu.csv`: a separate, post-training CPU
  policy-call benchmark, one agent per call, one Torch thread, 10 warmup calls
  and 100 timed calls by default. It includes masking, action sampling and
  critic computation, round-robin on five fixed initial Blue observations
  at q=1. Mean/median/p95 and input/checkpoint hashes are saved. This is a
  small fixed-input benchmark, not latency over all deployment states or
  GPU inference latency. Use `--inference-repeats 0` to disable it.

RSS sums can double-count shared pages; sampling can miss peaks and short-
lived processes. CUDA allocator peaks exclude other processes and some
context/driver memory; device VRAM telemetry has a different scope. Missing
or unsupported values are null, never fabricated as zero. Concurrent runs
report **cost under the stated parallel protocol**, not isolated training
time. The single-run reference uses only seed 42, so throughput ratios are
exploratory rather than a paired five-seed sequential/parallel experiment.
The standalone CPU policy-call benchmark runs after all training cohorts,
not during their timed regions; do not derive inference latency from rollout
time. Repeat it under exclusive CPU load for stronger latency claims.

`--compute-units-per-hour RATE` is optional and records an assumed constant
rate times elapsed runtime, not actual billing. No dollar cost is inferred.
Inspect real Colab usage records for charged units. Energy or time missing
from telemetry is not imputed. Measure different cohort order/repetitions
before making a strong comparative cost or scaling claim.

## Local verification vs L4 evidence

CPU tests and CPU runs validate execution and reporting, not L4 speed or GPU
concurrency. Real-CUDA tests must pass on Colab for all five encoders before
using L4 measurements. Keep those results, the source snapshot, raw telemetry
and the five-seed pilot logs together. Do not replace existing T4 evidence
until the L4 campaign has actually completed and been checked.
