# Paper Benchmark: Five Encoders at 300k Ticks

The paper uses the final **300k stage** of the five-encoder benchmark. The
training source is pinned to `64daf9ff389cbdb93560a66cbf45cfcf3b3faa71`.
The current branch also includes the evaluation-time ablation code; it is not
the original training snapshot.

| Component | Setting |
|---|---|
| Encoders | NodeMLP, GCN, mean GraphSAGE, GAT, and GIN; shared structured action heads |
| Environment | CAGE 4, `random_host`; five Blue agents share one policy per run |
| Observation | Canonical v2, parser v4; 79 node features and 242 action slots |
| Training regimes | Full uses q=1; mixed-q samples uniformly from {1, 0.75, 0.5, 0.25} per episode |
| Masking | Persistent fixed-budget host masking after canonical memory updates |
| Training seeds | 42--46 for each encoder and regime; 50 runs |
| Paper checkpoint | 300,000-tick threshold; 301,396 committed ticks, 604 episodes, and 151 PPO updates per run |
| Training resources | Shared NVIDIA L4, 12 logical CPUs; up to five concurrent seed runs, two CPU workers per seed |
| Final evaluation | 30 CPU episodes per retention level and mode; environment seeds 10000--10029 |
| Model selection | 300k stage checkpoint, not the highest-scoring validation checkpoint |
| Aggregation | Average within each policy first, then report mean and sample SD across training seeds |

Use the [staged Colab notebook](../notebooks/colab_five_seed_300k_resume_500k.ipynb)
or the 300k CLI command in [Staged Parallel Training](STAGED_PARALLEL_TRAINING.md).
The staged configuration sets a final scheduler budget of 500k from
initialization and stops at an update boundary after crossing 300k.
Do not change that internal budget to 300k when reproducing the paper
checkpoint. The optional continuation to 500k is not part of the paper.

The original run bundle contains `manifest.json`,
`source_snapshot.tar.gz`, and the `stages/step_300000` checkpoint and
evaluation directories. The snapshot and archived run configurations are the
reproduction reference. Large checkpoints and raw evaluation logs are stored
separately from the Git source tree. [Canonical Ablations](CANONICAL_ABLATIONS.md)
specifies the immutable evaluation commit and the commands for a fresh run.

At q=1, Blue still has only native partial observations. NodeMLP has no encoder
message passing, but its edge action head receives relation inputs. The
ablation tests reliance at evaluation time, not training without propagation.
Compute measurements describe a shared training pipeline, not encoder-only
time or billed GPU-hours. The historical [500k protocol](ENCODER_RETENTION_PROTOCOL.md)
is retained separately and is not used to report the paper's 300k results.
