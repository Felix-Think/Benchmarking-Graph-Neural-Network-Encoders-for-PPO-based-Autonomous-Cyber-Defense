# Benchmarking GNN Encoders for PPO-based Autonomous Cyber Defense

Mã nguồn benchmark CAGE 4 của bài báo: **NodeMLP, GCN, GraphSAGE, GIN và
GAT x Full/mixed-q x năm seed (42–46)**, với canonical schema v2, parser v4
và structured actor-critic dùng chung. Kết quả chính gồm 50 lượt ở mốc
danh nghĩa **300k simulator ticks** (301,396 ticks thực tế mỗi policy).

- [Protocol của bài báo](docs/MAIN_PROTOCOL.md): thiết lập 300k, nguồn huấn
  luyện đã khóa và quy tắc đánh giá.
- [Notebook huấn luyện](notebooks/colab_five_seed_300k_resume_500k.ipynb):
  clone `main`, checkout commit gốc của benchmark và dừng ở mốc 300k.
  Xem [hướng dẫn staged run](docs/STAGED_PARALLEL_TRAINING.md) để thiết lập
  môi trường CUDA, backup và resume. Mốc 500k là tùy chọn, không thuộc
  kết quả chính của bài báo.
- [Ablation A0–A3](docs/CANONICAL_ABLATIONS.md): đánh giá checkpoint cuối
  300k với can thiệp quan sát hoặc encoder, không huấn luyện lại.
- [Bằng chứng chẩn đoán CAGE 2](https://github.com/Felix-Think/Benchmarking-Graph-Neural-Network-Encoders-for-PPO-based-Autonomous-Cyber-Defense/tree/cea1621aaa32ee7da752c63e3caf1545fd3e38c9):
  lưu riêng, không phải một phần của benchmark CAGE 4.

Checkpoint, log và kết quả thô của benchmark 300k được lưu trong gói artifact
riêng, không nằm trong bản hợp nhất mã nguồn này. Không dùng các lượt chạy
lịch sử 500k để thay thế kết quả 300k.

## Bắt đầu đọc

1. [Đọc từng bước để làm chủ code](docs/CODE_READING_GUIDE.md): observation -> action -> rollout -> PPO.
2. [Tra cứu v1 và mapping cũ/mới](docs/ARCHIVE.md): lịch sử trước refactor.
3. [Kiểm chứng trước/sau refactor](docs/REFACTOR_VALIDATION.md): test và tái lập số học.

**NodeMLP không phải Flat MLP flatten toàn graph.** Nó là MLP dùng chung trên từng
node với cùng action head như GCN. So sánh encoder không thay thế ablation A3
trên cùng checkpoint.
GraphSAGE hiện tại dùng cùng structured head; bản v1 có head khác nằm trong archive.

## Cấu trúc

```text
src/acd_benchmark/
  cyber/
    cc4_env.py                         Tạo raw CAGE 4 + năm Blue
    cc4_distribution.py                Chọn pivot official/random_host
    observation_schema.py              Feature names, dimensions, serialization
    topology.py                        Public subnet links và mission rules
    canonical_observation.py           Builder và temporal memory hiện tại
    cc4_canonical_env.py                Parse raw Blue obs, step/reset, status
    cc4_structured_action_env.py        Map 242 action slots sang native action
    benchmark_env.py                    Lắp một pipeline dùng chung train/eval
    canonical_observation_condition.py  Full/NoEvidence và diagnostic phụ
    dynamic_evidence_counterfactual.py  Zero/shuffle/time-shift evidence lúc eval
    dynamic_host_observation_mask.py    Output-retention stress test lúc eval
  rl/
    policies/
      actor_critic.py                   Categorical API, mask, sample/argmax
      structured_action.py              Head chung theo host/edge/global
      nodemlp.py                        Encoder không message passing
      gcn.py                            Encoder GCN
      graphsage.py                      Encoder mean GraphSAGE
      gin.py                            Encoder GIN
      gat.py                            Encoder GAT
      factory.py                        Tạo policy từ config
    rollout/rollout.py                  Multi-tick transitions, buffer
    rollout/parallel.py                 Hai môi trường, seed riêng, gộp theo thứ tự episode
    ppo/advantages.py                  SMDP GAE
    ppo/update.py                      PPO update
    ppo/training.py                    Vòng train và checkpoint
    ppo/evaluation.py                  Greedy/stochastic evaluation
    ppo/init_weight.py                 Khởi tạo trọng số
    tensorboard_logger.py              Scalars, config, histograms
scripts/
  inspection/inspect_benchmark.py       Xem shape/features/actions; không train
  training/train.py                    Một CLI cho cả năm encoder
  evaluation/evaluate.py               Final/best và các diagnostic
  evaluation/run_canonical_ablations.py  Matched A0-A3 trên checkpoint cuối 300k
  analysis/summarize_main.py           Tổng hợp paired training seeds
  experiments/run_encoder_matrix.py    Lịch 30 runs của cấu hình 500k cũ
  experiments/run_parallel_staged.py   Lịch 50 runs, năm seed/nhóm, dừng tại 300k
configs/experiments/                   Cấu hình staged 300k và cấu hình lịch sử
tests/                                Regression/unit/integration tests
docs/                                 Hướng dẫn, protocol và archive
results/qualification/                Bằng chứng qualification trước-refactor
runs/                                 Checkpoint/log local; ignored trên main
CybORG/                               Vendor CAGE 4; không cần đọc toàn bộ ngay
```

Các file __init__.py đánh dấu package, không chứa thuật toán.
pyproject.toml định nghĩa package/dependencies; uv.lock khóa toàn bộ môi trường;
.python-version chọn Python3.10; .gitignore giữ cache/checkpoint ngoài commit main.
[CybORG provenance](CybORG_UPSTREAM.md) ghi nguồn và bản vá đang giữ.
Workspace .code-workspace chỉ phục vụ editor.

## Môi trường và kiểm tra nhanh

Dùng thư mục repo này làm working directory. Giữ Python3.10 và uv.lock, không tự
nâng NumPy/Torch để “sửa warning”. Sau clone mới dùng uv sync --locked; trên máy
hiện tại dùng alias uvr của zsh.

```zsh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
uvr python -m scripts.inspection.inspect_benchmark --seed 123 --steps 10
uvr python -m pytest tests -q
```

Inspection in shape 5185, 242 action slots, feature names và vài random steps.
Tests kiểm tra parser/bộ nhớ, action mapping, policy masks, GAE, checkpoint và
evaluation. Warning Gym/pkg_resources là từ dependency cũ; traceback/failing test
mới là lỗi cần xử lý, không phải mọi warning.

## Một run train

Ví dụ smoke dưới đây chỉ kiểm tra plumbing, không dùng làm kết quả nghiên cứu:

```zsh
uvr python -m scripts.training.train \
  --encoder nodemlp --seed 42 \
  --total-simulator-steps 1000 --episode-steps 100 \
  --episodes-per-update 2 --eval-every-updates 2 \
  --periodic-eval-episodes 1 --eval-episodes 2 \
  --print-every-updates 1 --run-dir runs/main_smoke_nodemlp
```

Đổi encoder thành gcn và **đổi run-dir** để thử GCN. CLI không ghi đè run đã có
config.json. Để tiếp tục run đã có, dùng --resume; xem docs/RESUME.md.

Để tái lập bộ 300k của bài, dùng notebook staged hoặc CLI trong
[STAGED_PARALLEL_TRAINING.md](docs/STAGED_PARALLEL_TRAINING.md), không dùng
cấu hình smoke ở trên.

## Chạy cấu hình 500k lịch sử

Xem kế hoạch, chưa train:

```zsh
uvr python -m scripts.experiments.run_encoder_matrix \
  --config configs/experiments/encoder_retention_500k_cuda.json \
  --run-root runs/encoder_retention_500k_5seeds_cuda
```

Thêm `--foreground` để chạy sau khi CUDA smoke test thành công trên NVIDIA GPU.
Có thể dùng `--seeds 42` để chạy sáu cấu hình của một seed. Đây không phải
ma trận năm encoder tại mốc 300k của bài báo.

## Evaluation và TensorBoard

Train luôn đánh giá final cả stochastic và greedy, xuất ba JSON trong seed_N.
Chạy lại final/best bằng một file output mới:

```zsh
uvr python -m scripts.evaluation.evaluate \
  --run-dir runs/encoder_retention_500k_5seeds_cuda/nodemlp/full --seed 42 \
  --checkpoint final --episodes 30 --eval-seed 10000 \
  --output runs/encoder_retention_500k_5seeds_cuda/nodemlp/full/seed_42/recheck_final.json

uvr tensorboard --logdir runs/encoder_retention_500k_5seeds_cuda --port 6006
```

Mở http://localhost:6006 sau khi bạn chạy TensorBoard.
Đổi --checkpoint best để kiểm tra policy được chọn bởi validation.
Stochastic là metric chính; deterministic là diagnostic. Không chọn mode/chọn
checkpoint theo test score rồi báo đó là phép so sánh đã định trước.

### Thời gian và tài nguyên

Run mới tự ghi thời gian rollout/PPO update/evaluation, CPU time và mức sử dụng
CPU, peak RAM của process chính cùng worker, và peak CUDA memory khi dùng CUDA.
Các số đo có trong JSON và TensorBoard (`training/compute/*`, các namespace
evaluation `/compute/*`). `compute_summary.json` ghi thời gian toàn run sau khi
hoàn thành. Trên CPU, CUDA metrics là `null`, không phải 0. Không khôi phục được
peak RAM/GPU cho run cũ. Định nghĩa và giới hạn: [Compute metrics](docs/COMPUTE_METRICS.md).

### Recovery recall của dịch vụ OT

`ot_recovery_recall` là số lần gián đoạn OT đã phục hồi chia cho tổng số lần
gián đoạn đã phục hồi và chưa phục hồi tại thời điểm quan sát. Đây là tỷ lệ hoàn
thành phục hồi, không phải detection recall hay thời gian loại bỏ Red khỏi host.
`metrics_summary` trong JSON train/eval và các nhóm `cyber/` trên TensorBoard gồm:

| Metric | Giá trị đóng góp từ mỗi episode |
|---|---|
| `ot_recovery_recall` | Đã phục hồi / (đã phục hồi + chưa phục hồi), trong [0, 1]; cao hơn tốt hơn |
| `ot_recovery_count` | Số lần gián đoạn đã phục hồi |
| `ot_unrecovered_count` | Số lần gián đoạn chưa phục hồi khi episode kết thúc |

Không có gián đoạn thì recall là `None`; có gián đoạn nhưng chưa phục hồi được
lần nào thì recall là 0. Đơn vị đếm là lần gián đoạn, không phải host duy nhất.

Mỗi episode có trọng số bằng nhau, sau đó mỗi training seed có trọng số bằng nhau.
`std` cấp episode là độ lệch chuẩn của các tỷ lệ từng episode, không gộp tất cả
sự kiện rồi chia. `n`/`missing`
đếm episode ở cấp đầu và seed ở cấp sau. TensorBoard bỏ qua `None` nhưng vẫn ghi
`n`/`missing` và hai loại số đếm; không có điểm recall không đồng nghĩa recall bằng 0.

Recall bị giới hạn bởi thời gian episode: sự cố muộn có ít thời gian phục hồi hơn.
Đọc cùng availability và số lần chưa phục hồi; không xem chưa phục hồi là không
bao giờ phục hồi được. Event gốc vẫn giữ timestamp và `ttr_ticks` để audit; các ca
chưa phục hồi giữ `ttr_ticks=None`, không gán thời gian đã theo dõi thành TTR.

Metric mới thay TTR tổng hợp và dùng cùng công thức với `ot_recovery_rate` cũ.
`aggregate_seeds()` đọc được key rate cũ và xuất recall; không đổi tên giá trị
thời gian thành recall. JSON/TensorBoard cũ không tự cập nhật. Run đang chạy/resume
giữ source commit đã khóa; không đổi source giữa chừng chỉ để đổi metric báo cáo.

Diagnostic từng điều kiện, vẫn dùng CLI evaluate và output riêng:
- --condition no_evidence: xóa sensor features của policy đã train Full.
- --counterfactual shuffle_hosts: đổi host mang evidence.
- --counterfactual time_shift --time-shift-lag 6: làm trễ evidence.
- --retention .5 --mask-process persistent: giữ dynamic features của một nửa host.
- --retention 1/.75/.5/.25 cần gọi thành bốn lệnh với giá trị số riêng.

Host-mask hiện là output stress test: không xóa topology/global/mask, không ngăn
builder cập nhật memory, không phải chỉ bỏ sensor, không phải subnet masking.
Các output bị can thiệp được gắn metadata; không ghi đè evaluation gốc.
NoEvidence train từ đầu dùng --observation-condition no_evidence trong train,
khác hoàn toàn can thiệp observation tại evaluation.

## Đọc output

| File | Mục đích |
|---|---|
| config.json | Schema/parser, PPO, seed, encoder, số tham số, runtime controls |
| checkpoint.pt | Trọng số/optimizer/history cuối ngân sách |
| best_checkpoint.pt | Checkpoint tốt nhất trên periodic validation, nếu có |
| periodic_evaluation.json | Tiến trình validation và lần được chọn best |
| training_summary.json | Ticks/decisions/episodes/updates thực tế |
| evaluation_stochastic.json | Raw return và action counts, mode chính |
| evaluation_deterministic.json | Raw return greedy, diagnostic |
| evaluation_comparison.json | Hai mode trên cùng eval seeds |
| tensorboard/ | Training losses, KL/entropy, returns, validation |

Kiểm tra ma trận 500k lịch sử:

```zsh
uvr python -m scripts.analysis.matrix_status \
  --run-root runs/encoder_retention_500k_5seeds_cuda
```

Đọc analysis_summary.json theo encoder/regime/q. Training seed là đơn vị
thống kê, không coi30 evaluation episodes là30 lần train độc lập.

## Notebook Colab Cho Cấu Hình 500k Lịch Sử

Pipeline CUDA dùng hai worker CPU thu thập bốn episode/update và GPU cập nhật
PPO. Evaluation dùng bản sao policy trên CPU, đồng bộ từ learner. Không thêm
thí nghiệm CPU đối chứng và không thay đổi dữ liệu các run cũ.

- Notebook: [colab_cuda.ipynb](notebooks/colab_cuda.ipynb).
- Hướng dẫn: [COLAB_CUDA.md](docs/COLAB_CUDA.md).
- Cấu hình: [encoder_retention_500k_cuda.json](configs/experiments/encoder_retention_500k_cuda.json).

```zsh
uvr python -m scripts.experiments.package_colab
```

Upload archive trong `dist/` cùng notebook lên Colab. Phải chạy smoke test CUDA
thành công trước khi chạy dài; test trên M4 không xác nhận được GPU.

## Điều chưa được kết luận

Observation utility đã có bằng chứng trên NodeMLP năm seeds. Điều đó không
chứng minh GCN sẽ thắng hoặc đã hội tụ. random_host không phải structural topology
generalisation. Các curve và kết quả v1 không được đổi nhãn thành v2.
Xem MAIN_PROTOCOL trước khi bổ sung encoder, partial-observation process hoặc claim mới.

## Resume Và Log Tiến Độ

Xem [RESUME.md](docs/RESUME.md). Notebook dùng RESUME=True để tiếp tục cùng run.
latest_checkpoint.pt lưu sau mỗi PPO update và validation hoàn tất; không tiếp tục
giữa một episode. Log mỗi50 episode ticks; PPO loss/KL in sau mỗi update.
Run cũ không có checkpoint phục hồi mới phải giữ riêng, không tự chạy lại từ đầu.
