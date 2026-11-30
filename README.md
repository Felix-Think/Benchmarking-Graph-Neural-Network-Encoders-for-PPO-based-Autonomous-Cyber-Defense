# Benchmarking GNN Encoders for PPO-based Autonomous Cyber Defense

Research code for *Robustness of Graph-Encoded PPO Policies under Persistent
Partial Observability in Multi-Agent Cyber Defense*.

The CAGE 4 benchmark compares five encoders (NodeMLP, GCN, GraphSAGE, GAT,
and GIN) under Full and mixed-q training, using seeds 42--46 for each
configuration. The paper reports 50 final-stage policies at a nominal
budget of 300,000 simulator ticks (301,396 committed ticks per policy).
The configurations share the canonical observation and memory pipeline,
structured actor-critic heads, and duration-aware PPO.

## Reproduce the Paper

| Task | Entry point |
| --- | --- |
| Train and evaluate the 300k stage | [Colab notebook](notebooks/colab_five_seed_300k_resume_500k.ipynb) and [staged training guide](docs/STAGED_PARALLEL_TRAINING.md) |
| Review the experiment settings | [300k benchmark protocol](docs/MAIN_PROTOCOL.md) |
| Run matched evaluation-time ablations A0--A3 | [Ablation guide](docs/CANONICAL_ABLATIONS.md) |
| Locate run artifacts and historical evidence | [Artifact index](results/README.md) |

The notebook clones `main` and checks out the original training source,
`64daf9ff389cbdb93560a66cbf45cfcf3b3faa71`. It stops at the 300k stage
unless the optional 500k continuation is explicitly enabled. The paper does
not use the continuation results. For a private repository, provide a
read-only `GITHUB_TOKEN` through Colab Secrets, not in the notebook.

The immutable evaluation source for the reported ablations is
`1e206bcf3f2c37f28e39c07d855c5aeb259d07ca`. Use that commit to reproduce
the original source fingerprint. Current `main` retains the evaluation
pipeline; a fresh run records its own fingerprint. Original checkpoints,
logs, and raw evaluation records are kept in separate artifact bundles.

The [CAGE 2 diagnostic evidence](https://github.com/Felix-Think/Benchmarking-Graph-Neural-Network-Encoders-for-PPO-based-Autonomous-Cyber-Defense/tree/cea1621aaa32ee7da752c63e3caf1545fd3e38c9)
is kept separately and is not part of the CAGE 4 benchmark.

## Install and Check

From the repository root, use Python 3.10 and the dependency lockfile:

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
uv run --no-sync python -m scripts.inspection.inspect_benchmark --seed 123 --steps 10
uv run --no-sync python -m pytest tests -q
```

The inspection command checks observation shapes and the 242 action slots
without training. The suite covers the observation parser, action mapping,
encoder variants, PPO, checkpoint recovery, and ablation invariants.
CUDA-specific tests require compatible GPU hardware.

## Preview the 300k Run

```sh
uv run --no-sync python -m scripts.experiments.run_parallel_staged \
  --stage-ticks 300000 --no-bind-cpus --run-root runs/cage4_paper_300k
```

This prints the plan without creating a run or training a policy. For the
actual experiment, use the pinned notebook or CLI in the staged guide,
with CPU affinity enabled for comparable timing. The reported setup used
a shared NVIDIA L4 and 12 logical CPUs, with up to five concurrent seed
runs. See [resume instructions](docs/RESUME.md) before restarting a run.

## Evaluate an Archived Checkpoint

With the 300k stage bundle in place, the following evaluates NodeMLP Full
at `q=0.25` and writes a separate output:

```sh
uv run --no-sync python -m scripts.evaluation.evaluate \
  --run-dir runs/cage4_paper_300k/stages/step_300000/nodemlp/full \
  --seed 42 --checkpoint final --episodes 30 --eval-seed 10000 \
  --retention 0.25 --mask-process persistent \
  --output results/recheck_nodemlp_full_seed42_q025.json
```

The primary results use stochastic evaluation of the final stage checkpoint,
not the validation-selected checkpoint. Greedy evaluation is supplementary.
The archived `evaluation_retention.json` stores results by retention level.
Average evaluation episodes within each trained policy, then summarize across
training seeds. Evaluation episodes are not independent training runs.

## Interpret the Results

- Full training uses `q=1`. At `q=1`, no additional host masking is
  applied, but Blue still has only the simulator's native partial observations.
- Persistent masking suppresses selected dynamic host features after the
  canonical memory update. It does not remove hosts, change graph relations,
  or alter action eligibility.
- NodeMLP encodes each node independently. Its policy still uses pooled
  context and receives relational inputs through the edge action head.
  Comparing encoders is distinct from A3, which disables inter-node
  propagation in the same trained GNN policy.
- OT recovery recall is the fraction of outage events recovered by episode
  end. It is undefined when no outages occur and is not a measure of recovery
  time. Read it alongside OT availability and unrecovered outages.
- [Compute metrics](docs/COMPUTE_METRICS.md) measure the training pipeline.
  Per-seed timing under concurrency is not GPU billing time, and PyTorch
  CUDA allocation is not total GPU memory use.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `src/acd_benchmark/cyber/` | CAGE 4 interface, canonical observations, memory, and masking |
| `src/acd_benchmark/rl/` | Encoders, policy heads, rollout collection, and PPO |
| `scripts/experiments/run_parallel_staged.py` | Five-seed staged training and checkpoint recovery |
| `scripts/evaluation/` | Final evaluation and matched A0--A3 ablations |
| `configs/experiments/` | Reproduction configurations |
| `tests/` | Regression and integration tests |
| `CybORG/` | Vendored simulator; see [upstream provenance](CybORG_UPSTREAM.md) |

See the [code reading guide](docs/CODE_READING_GUIDE.md) for a module-by-module
walkthrough and the [archive index](docs/ARCHIVE.md) for earlier code and
qualification runs.
