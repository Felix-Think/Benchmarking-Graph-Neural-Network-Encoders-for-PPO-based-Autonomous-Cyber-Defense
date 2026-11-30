# Canonical checkpoint ablations A0 to A3

These are evaluation-time reliance tests, not retraining ablations. They do not
establish that message passing is necessary to learn a useful policy. Original
checkpoints, simulator connectivity, action eligibility and reward are unchanged.

## Frozen experiment

- 50 final 301396-tick policies: five encoders, Full/mixed-q, seeds 42 to 46.
- A0 identity at q=1 and q=0.25 for all policies.
- A1 zero the complete `DYNAMIC_NODE_FEATURES` block at q=1 for all policies.
- A2 shuffle the same dynamic block at q=1 for all policies. Within each subnet,
  a random derangement is sampled independently per agent/episode and held fixed
  through the episode. Singleton strata stay unchanged; actual moved counts and
  host mappings are saved. Host role columns are not shuffled.
- A3 suppress encoder propagation edges at q=1 and q=0.25 for the four GNNs.
  GCN/GAT retain layer-added self loops, SAGE its root term, and GIN its epsilon
  root term. Relations passed to action heads and raw observations stay intact.
- Memory is updated by the original canonical parser before interventions.
- Stochastic action selection, 30 episodes per condition, 499 ticks per episode.
- Fresh environment seeds 70000 to 70029 and action seeds 71000 to 71029.
  Action RNG resets separately for each episode, condition and policy; this is a
  paired evaluation protocol distinct from the earlier whole-evaluation stream.
- Persistent mask seed 72000, independent intervention seed 73000.
- 280 conditions and 8400 episode executions. Episode seeds are nested within
  training seeds; summary uncertainty is sample SD across training seeds.
- CPU evaluation, configurable concurrent processes, one Torch/BLAS thread each. Local
  evaluation time must not be relabeled as the original L4 training cost.

## Run and resume

For the exact archived evaluation source, use a clean checkout of commit
`1e206bcf3f2c37f28e39c07d855c5aeb259d07ca` with its Python 3.10 environment.
Its evaluation source fingerprint is
`d3411218aaa882abb5ad23d2a5b3c0a597c93d0f0a99964c9f55aebd4b033ec9`.
The current branch retains the same evaluator but uses a new fingerprint
after removing unrelated pilot files and tests. It can start a fresh run;
resuming an archived run requires the matching source and manifest.

Provide the separately archived training bundle or a reproduction of the
original 300k stage. The bundle must have `manifest.json` and
`source_snapshot.tar.gz` at its root, and a `stages/step_300000` directory
containing per-run configs and final checkpoints. Use a new output directory
so the published experiment artifacts are not overwritten.

```bash
TRAIN_ROOT=runs/cage4_paper_300k
ABLATION_ROOT=results/ablation_300k_reproduction
.venv/bin/python -u -m scripts.evaluation.run_canonical_ablations \
  --source-stage "$TRAIN_ROOT/stages/step_300000" \
  --output "$ABLATION_ROOT" --workers 4 --run
```

Omit `--run` to prepare only the manifest and run
`scripts.evaluation.verify_canonical_ablation_checkpoints` with the same
`--output` to check checkpoint invariants. Then add `--run --resume` to
start the evaluation.

After interruption, run the same command with `--resume`. Each completed episode
is atomically committed; resume validates its checkpoint/source/seeds identity.
Interrupted episodes are rerun, not filled or averaged from partial trajectories.
Adding `--background` detaches the coordinator from the terminal. On macOS it
holds an idle-sleep assertion for its lifetime; leave the machine powered and
the laptop lid open. To stop, send SIGTERM to the PID in `status.json`, then
resume later. A background launch itself does not mean the experiment completed.

```bash
.venv/bin/python -m scripts.evaluation.run_canonical_ablations \
  --output "$ABLATION_ROOT" --status
```

`status.json` and `coordinator.log` track the queue. Each condition has a
`console.log`, per-episode records including raw cyber metrics/action counts, and
a summary after all 30 episodes. CSV summaries show paired intervention-minus-A0
deltas and explicitly mark incomplete training-seed grids. Return/availability
deltas below zero indicate degradation; burden deltas above zero indicate harm.

Before the formal run, use a distinct smoke-test output with `--episodes 1
--encoders gcn --regimes full --training-seeds 42`. Do not pool its results with
the formal 30-episode experiment. Run invariant tests in
`tests/test_canonical_ablations.py` first.

Source code is frozen and archived in the manifest. A resume with changed source
or protocol is rejected. Checkpoint/config SHA256 hashes and comparison with the
archived training source are recorded before execution. Do not modify the code
while the queue is active. No Git commit/push is performed by this runner.
