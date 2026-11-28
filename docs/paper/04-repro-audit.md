# 04 · 工程可复现性审稿意见

> 对象：`docs/paper/01-draft.md`（Draft v1, 2026-11-28）· 证据目录：`experiments/`
> 四条主线：①单设备外部效度 ②TensorRT 10.16 vs 10.3 与引擎不可移植 ③复现信息充分性 ④第三方单卡可复现性
> 本文不改稿，只给 fatal / major / minor 清单 + 第三方复现缺失信息清单。

## 0. 审稿口径

- **只读对账**：凡标"实测"的数字，都是我用项目自带 `.venv`（Python 3.11.9 / numpy 1.24.3 / scipy 1.15.3）从 `experiments/` 下原始 JSON 重算的，脚本见附录 A，可重跑。
- **判定标准**：`fatal` = 不修则核心主张不成立、或与自身证据矛盾；`major` = 审稿人必然追问，需补证据或改措辞；`minor` = 口径/表述瑕疵。
- **证据等级**：`docs/11/14/15/16` 只作背景（自述"已 FIXED"不作为证据）；判定只认 `experiments/` 的原始 JSON 与 `code/` 的实现。

## 1. 先说我核对通过的（不是全盘否定）

| 稿件声明 | 我的核对结果 | 判定 |
| --- | --- | --- |
| 表 4 边缘 r18 1.60×（1.59–1.61）、−33% 功耗、−58% 能耗 | 由 `edge30n/*.json` 重算：1.588/1.590/1.608/1.596 → 1.60；16.15 W→10.83 W（−33.0%）；46.39→19.50 mJ（−58.0%） | 真账 |
| 表 4 边缘 ViT 1.38×（1.17–1.46）、−28% 功耗、−48% 能耗 | 1.166/1.464/1.446/1.453 → 1.38；9.09 W→6.59 W（−27.5%）；按"先平均能耗再取比"−47.5%→48% | 真账 |
| BH 校正后 0/18 显著 | 我用**交付树里唯一存在的** `sweep30/`（旧管线）独立重算：仍 0/18（最小 p 为 tissuemnist INT8 p=0.0075 → q=0.135） | 稳健，是全文最硬的一条 |
| 表 1 的 CI 与均值 | 与 `experiments/post/stats_sweep30n.md`、`tables.md` 逐字一致 | 一致，但源的原始目录不在交付树（见 F1） |

## 2. FATAL（3 条）

### F1 · 交付树里没有正文任何一张表所依赖的原始工件

- **稿件**：§3.9（L231–233）"Each experiment directory carries a `manifest.json` (file SHA-256, code hash, git commit, environment versions); every per-configuration raw JSON is retained"；Declarations（L439–441）"released with the submission"；Appendix A（L505–510）列出 `experiments/sweep30n/`、`verify/`、`repeat/`、`batcharch9/`。
- **实测**：
  - 全项目 **0 个 `manifest.json`**、**0 个 `.log`**（`scripts/make_manifests.py` 存在但从未落盘）；
  - `experiments/` 下**不存在** `sweep30n/`、`verify/`、`repeat/`、`batcharch9/`；`post/stats_sweep30n.md` 正文自己引用的 `experiments/sweep30n/stats_summary.json` 与 `experiments/verify/noop_*.json` 均为悬空引用；
  - 唯一存在的完整扫描 `sweep30/`（90 个 JSON）是稿件明确弃用的 **per-split 归一化**管线（`pathmnist_r18…dense.json` 的 `base.acc=0.8379` 正是 `post/norm_compare.md` 的 per-split 列）。
- **我按 `sweep30/` 重算 vs 稿件表 1**：

| 架构 | 稿件 FP16 | sweep30 重算 | 稿件 INT8 | sweep30 重算 |
| --- | --- | --- | --- | --- |
| r18 | 2.94 [2.91, 2.98] | **2.91 [2.87, 2.96]** | 4.06 [3.90, 4.21] | **3.98 [3.85, 4.11]** |
| r50 | 2.57 [2.54, 2.61] | 2.57 [2.53, 2.61] | 2.94 [2.81, 3.06] | 2.94 [2.84, 3.05] |
| vit | 1.39 [1.29, 1.50] | **1.53 [1.36, 1.70]** | 0.91 [0.84, 0.98] | **0.89 [0.80, 0.98]** |

  （差异来源是"不同权重 + 不同归一化"，不能证明表 1 算错；但足以证明**交付物无法重建表 1/3/5 与表 2**。）
- **影响**：这不是"第三方能不能复现"，是"审稿人能不能核对"。而 `manifest.json` 这一句是稿件在 §3.9 与 Declarations 两处对读者的明确承诺，现状为假。
- **最小修复**：把 `sweep30n/`(90)、`verify/`(9)、`repeat/`(27)、`batcharch9/`(27)、`logs*`、`manifest.json` 一并入交付；若只在远端，写明远端路径与获取方式，并删除"released with the submission"。

### F2 · 边缘协议描述与代码、数据三方不一致，且 600 s 热数据来自被弃用的旧权重

- **稿件**：§3.6（L206–207）"200 iterations after 50 warm-up; board power read from `tegrastats` (`VDD_IN`, 500 ms sampling)"；§4.6（L338–340）"Over 600 s, FP32 averages 16.48 W with a peak of 71.875 °C … GPU frequency dropping to 61%"。
- **代码**（`code/orin_measure.py`）：
  - L163 `measure_latency(..., iters=200, warmup=30)` —— warmup **硬编码 30**，`run_edge30n.sh` 也没有 `--warmup` 选项；
  - L195 `tegrastats --interval 200` —— **5 Hz（200 ms）**，不是 500 ms；
  - `scripts/run_edge30n.sh` 传 `--sustain-sec 30` —— **30 s**，不是 600 s。
- **数据**：`edge30n/*.json` 的 `power.samples=145`（≈30 s × 5 Hz），其中 PathMNIST r18 FP32 为 16.09 W / 59.66 °C；而 16.48 W / 71.875 °C / 61% 出自 `experiments/orin_evidence/thermal_pathmnist_r18.json`（`samples=1185`≈600 s×0.5 s），其 `"onnx": "models30/pathmnist_r18_…_dense.onnx"` —— **旧 per-split 权重**。
- **影响**：稿件把两套协议写成一套；表 4 的 −33%/−58% 来自 30 s 段，而"热稳态"段落来自旧模型。第三方照 §3.6 做，任何一栏都对不上；且与 §3.2（L155）"All results in this paper use the corrected pipeline"直接冲突。
- **最小修复**：§3.6 拆成"工作站/边缘 × 哪段运行 × 哪个模型"三段；说明 600 s 数据的模型来源，或补一次 600 s × `_tn` 模型。

### F3 · 表 3 与稿件自己的统计工件、自己的排除规则冲突

- **稿件**（§4.3, L293–305）：PathMNIST INT8 **n=9**、−0.0010、p=0.407、q=0.814；OCTMNIST INT8 **n=9**、−0.0020、p=0.181、q=0.780；"largest absolute change is **0.20 pp**"。
- **工件**（`experiments/post/stats_sweep30n.md`，生成器 `code/analyze_stats.py:112` `NOOP_ARCHS={"vit"}`）：PathMNIST INT8 **n=6**、−0.0016、[−0.0062,+0.0030]、p=0.418、q=0.835；OCTMNIST INT8 **n=6**、−0.0030、[−0.0081,+0.0021]、p=0.188、q=0.835；最大 |Δacc| = **0.30 pp**。
- **影响**：`n=9` 意味着把 ViT 的 no-op INT8 配对又算回"INT8 保精度"家族 —— 正是 `docs/15` 的 N8 声称已修的那一处；而 §4.2 全篇在论证"ViT 的 INT8 Δacc 无解释力"。摘要（L33）、§4.3（L303）、结论（L426）三处引用的 0.20 pp 上界因此失真。
- **最小修复**：用 `analyze_stats.py` 的输出重出表 3（n=6），把 0.20 pp 改为 0.30 pp；或改为按 dataset×precision×arch 报并明示家族定义。

## 3. MAJOR（9 条）

### M1 · 单设备外部效度：把两台同厂商设备的结果写成普适结论，且有一处被自身表格反驳

- L369–371 "It is the only rung that paid off on **both devices for all three architectures**" —— 边缘**从未测 ResNet-50**：`edge30n/` 8 个文件全为 `{r18, vit} × 4 数据集`，`orin_evidence/` 只有 r18，`edge/`、`edge30/` 同样无 r50。
- L22–24 摘要 "four serving paths (FP32, FP16, INT8 PTQ, and 2:4 structured sparsity), built and measured … on an RTX 4090 workstation **and on** a Jetson Orin Nano Super" —— 与 §3.4（L180）"edge: FP32 / FP16 only"自相矛盾：边缘既无 INT8 也无 2:4。
- L26 "**FP16 is the reliable gain**" —— "可靠"的证据是 2 台设备、同厂商、同栈（TensorRT）、同数据集族。
- **修复**：把 "both devices / all three architectures / four paths" 改为实际覆盖（2 设备；边缘 2 架构 2 精度），把 reliable 限定为 "on both devices tested"。

### M2 · 可迁移清单倒置：把最不可能迁移的那条列为 "intended for transfer"

- L470–472："The claims intended for transfer are the qualitative relationships (FP16 gain, **INT8 non-application on the ViT**, sparsity without retraining)"。
- 但 L407–408（限制 3）自己写 "the ViT's no-op finding should be re-tested on standard ViT variants before being generalized"；L410–411（限制 5）写版本/tactic 未受控。
- 且 "our ViT" 不是 Dosovitskiy ViT：`code/deploy_sweep.py:63–96` 是自建 6-block、无 CLS token、mean-pooling、`q=k=v` 的 `MultiheadAttention`，引文却是 `[ViT2021]`。
- **修复**：可迁移清单改为（i）体积比检查法（ii）FP16 方向性（iii）未重训稀疏无收益；ViT no-op 降为 "observed on this graph/toolchain, transfer requires re-test"，并注明 "our ViT ≠ Dosovitskiy ViT"。

### M3 · TensorRT 版本差异被降为 minor，但它是中心负结果的结构性混淆

- L410–411 只承认 "tactic heuristics and INT8 coverage differ across versions and are **not controlled** here"。
- 事实：no-op 判定本身就是 builder 的 tactic 选择结果。工作站在 10.16.1.11 / SM 8.9 上观测到；边缘 10.3 / SM 8.7 上 INT8 根本建不起来（L184–186）——**没有任何一个版本的对照**能区分"这张导致 no-op"与"10.16.1.11 对这张图的选择"。
- 而 §4.2（L283–287）把机制写成"TensorRT elects non-integer tactics"，L380–383 又写 "same device, same runtime, same ISA"——"same runtime"只在工作站内部成立。
- **修复**：在同一张 4090 上换一个 TensorRT 版本（或容器）重建同一 ONNX 并报体积比；做不到就把结论限定为 "on TensorRT 10.16.1.11 / SM 8.9"。

### M4 · 引擎不可移植只说了"必须本地构建"，没说三个后果

- L181 "Engine build: Local to each device (engines are not portable across GPU architectures)" 是必要条件，但缺：
  (a) 论文**没有发布任何 engine**（`models/` 下只有 onnx 与 npz，无 `.plan`/`.pt`），"released harness"不含可执行引擎；
  (b) 体积比判据必须在目标卡上重新 build 才成立——0.16 / 1.00 不能套到别的卡；
  (c) 表 1（4090D / SM 8.9 / TRT 10.16）与表 4（Orin / SM 8.7 / TRT 10.3）并排，读者会误以为同一 ladder 可比。
- **修复**：§3.4 加一句 "no engine is shipped; every number must be rebuilt locally"；表 1/表 4 标题标 SM 与 TRT 版本。

### M5 · 边缘每格 n=1、无方差，并把"同图不同权重"的 25% 延迟差当离群

- `edge30n/` 每格 1 次 build、1 次运行、seed 0；ViT FP32 p50 = 1.992（blood）/ 2.499（breast）/ 2.481（oct）/ 2.488（path）ms，而 FP16 四格都是 1.707–1.716 ms。同一网络、同一输入形状、只换权重 → FP32 引擎差 25%，最可能是 build 间 tactic 不同；L331–332 归因为"基线测得 1.99 ms"。
- **修复**：ViT 四格各重建 3 次（成本约 12 × 40 s）报 CV；若 FP32 引擎确在 1.99 / 2.49 两簇间跳，则该"离群"是 ViT 的 tactic 不稳定 —— 反而加强 M2/M3。

### M6 · 边缘精度口径未披露：前 1000 张测试图

- `code/make_edge_bundle.py:17,27-28`（`N=1000; x=x[:n]`）→ `edge30n` 的 `test_n=1000`（PathMNIST 测试集 7180，仅 14%）；端到端 `n=300`。
- 稿件不报边缘精度，但 `docs/15` N4 拿 0.918 / 0.864 与工作站全测试集比；一旦被引用即错。
- **修复**：§3.1 或 §3.6 注明边缘精度用前 1000 张，不可与工作站全测试集直接比。

### M7 · "INT8 在边缘不可用"的归因超出交付证据

- L184–186："both the MinMax and Entropy calibrators **crash inside `calibrateEngine`**"，"rejected … on TRT 10.3 **and** on TRT 10.16"。
- 交付证据只有：`orin_evidence/int8_entropy_pathmnist.json` = `{"status":"FAILED","error":"RuntimeError('build returned None')"}`；`int8_qdq_path3.json` = 10.3 的 DequantizeLinear 报错。**没有** calibrateEngine 崩溃日志、**没有** MinMax 失败工件、**没有** 10.16 上 QDQ 被拒的工件（`models/path_qdq2/3.onnx` 在，结果 JSON 无）。
- 且 "build returned None" 与 **256 MB workspace 耗尽**不可区分（§3.4 自述 Orin workspace 只有 256 MB）。
- **修复**：补日志或重试（提高 workspace / 调小 calib batch）后再说"crash"；否则把结论降为"在我们这套 256 MB workspace + JetPack 6.2 配置下未成功"，不要写"该工具链不可用"。

### M8 · 计时口径三处不一致未披露，CV 的含义被高估

- 主扫描 `--bench-iters 300`（`run_sweep30n.sh`），重复性 `--bench-iters 500`（`run_repeat_latency.sh`）→ L202 "300–500" 是把两套混写。
- 三次"独立构建"在两块**不同 GPU** 上交替：`--device cuda:$((i % 2))` → run1=cuda:1、run2=cuda:0、run3=cuda:1；且校准缓存 `checkpoints/{tag}_{variant}_{prec}.calib` 会被后两次直接读回（`deploy_sweep.py:191–199`）→ 三次不是"独立校准"。
- 主扫描两块卡**同时在跑**（`run_sweep30n.sh` 的 GPU0/GPU1 两个循环并行），功耗/时钟耦合未披露；§4.5 只承认 batch9 并发。
- **修复**：写清 iters 与设备分配、声明 calib cache 复用、声明主扫描双卡并行；或把 "three independent builds" 改为 "three rebuilds on alternating devices with cached calibration"。

### M9 · 硬件标识错误：写的是 RTX 4090，实测是 RTX 4090 **D**

- 证据：`experiments/sweep30/*.json` `"gpu": "NVIDIA GeForce RTX 4090 D"`；`experiments/env_report.txt` `GPU0 NVIDIA GeForce RTX 4090 D 23.5 GiB cc8.9`（且为 2 卡）。
- 4090D 与 4090 的 SM 配置/功耗上限不同；这是"第三方用 4090 复现不出数字"的第一嫌疑，也直接影响 M1 的"可迁移"判断。
- **修复**：全文改 RTX 4090 D（24 GB, SM 8.9），表 1 标题注明。

## 4. MINOR（12 条）

| # | 位置 | 问题 | 证据 |
| --- | --- | --- | --- |
| m1 | L29–30 vs L275 vs 表 2 | "9 of 9 dataset–architecture checks" / "9 of 9 CNN + 3 of 3 ViT" / 表 2 只有 6 行 CNN，三处口径不一 | 表 2 行数 |
| m2 | L275 | "CNN quantize to 0.16–0.21" 只是 batch=1 | `post/batch_noop.md`：r18 0.155–0.246、r50 0.206–0.260 |
| m3 | L30 | "outputs differ by 0 to 1.3e-3" 与表 2 冲突（Path ViT 0.00，Blood ViT 5.7e-4） | 表 2；1.3e-3 只见于 `docs/15` |
| m4 | L318–320 | "PathMNIST ViT FP32 measured 0.349 ms there" 无工件支撑 | `batcharch/pathmnist_vit.json` b1 fp32 = 0.2213 |
| m5 | L334–336 | 端到端 2.995/1.901 ms 是 PathMNIST 单集值，其余三集 2.970–2.985 / 1.887–1.898 | `edge30n/e2e30n_*.json` |
| m6 | L192 | "necessary condition" 偏强；0.9 阈值无标定，部分量化仍可通过 | `post/batch_noop.md` |
| m7 | L200–204 | 工作站 bench 复用同一个 `torch.randn` 输入 300 次；无 L2 flush、无 clock lock、无 persistence 声明 | `deploy_sweep.py:231` |
| m8 | L469 | "CUDA 12.x" 不足；sweep JSON 记 torch 2.8.0+cu128，`env_report.txt` 记 2.2.1+cu121（两套环境并存，未说明正文出自哪套） | 两处原文 |
| m9 | L470 | 未设 cudnn 确定性/关闭 benchmark；"同 seed 同机一致"不能当跨硬件可复现 | `deploy_sweep.py:129–155` |
| m10 | 表 5 | 稀疏结论依赖 `sweep30n`；交付的 `sweep30/` 同配置为 1.21×（blood r18）、0.74×（blood vit），acc 0.308/0.716，与表 5 的 1.01–1.03×/0.19 完全不同 | 我的重算（附录 A） |
| m11 | L309–311 | "FP32/FP16/INT8 ordering is identical in every repetition" 与紧随的 ViT INT8 0.2230 > FP32 0.2213 读起来矛盾；应写 run-to-run 顺序一致 | `post/repeat.md` |
| m12 | Appendix A | 路径与实际不符：`batcharch9/`（实为 `batcharch/`）、`sweep30n//verify//repeat/`（不存在）、`orin_evidence/`（600 s 热与 INT8 失败证据所在）未列入 | 目录实况 |

## 5. 第三方复现所需信息缺失清单

| 类别 | 缺失项 | 为什么必须要 | 稿件现状 |
| --- | --- | --- | --- |
| 硬件 | 精确型号字符串（4090**D** vs 4090）、SM、显存、功耗上限、时钟锁定/persistence、驱动版本、是否双卡同跑 | 引擎 tactic 与频率直接受其影响 | 稿件仅 "RTX 4090"；驱动/功耗/时钟全缺 |
| 软件 | TRT 精确版本+构建号、CUDA、cuDNN、torch、Python、OS/JetPack、numpy/scipy | 数字按版本漂移（M3） | 有 TRT 与 torch（JSON 字段）；CUDA 只写 "12.x"，其余缺 |
| 数据 | `medmnist` 包版本、split 文件哈希、raw uint8 SHA-256 清单、bundle 生成参数 | 归一化与校准都依赖 | 有 `make_edge_bundle.py`，无哈希清单 |
| 训练 | 增强（无）、AMP/dtype、cuDNN 确定性开关、初始化种子、checkpoint 复用规则（`[reuse]` 分支会静默复用旧 ckpt） | 复现 base acc | 只有 JSON 里的 base acc，无 `.pt` |
| 校准 | MinMax/Entropy、calib 数量与来源（`val[:512]`）、calib 缓存内容与复用 | INT8 scale 决定精度与体积 | 有代码，无 calib 文件 |
| 引擎构建 | workspace、BuilderFlag 组合、tactic 过滤/timing cache、optimization level、builder 随机性 | 体积比与延迟的核心 | 只有 workspace 与 FP16/INT8/SPARSE |
| 延迟 | 每配置 warmup/iters、输入是否固定随机张量、L2 flush、clock lock、p50/p95 定义、CUDA graph | 口径不同就差 10–20% | JSON 不记录 iters/warmup；固定随机输入未声明 |
| 精度 | 测试集是否全量（工作站全量；边缘前 1000）、engine 逐图 sync 执行方式 | 可比性 | 边缘口径未披露（M6） |
| 功耗/热 | tegrastats 版本、采样间隔、sustained 时长、功耗模式（MAXN_SUPER）、环境温度、外设 | 能耗/温度不可比 | 200 ms/30 s，与稿件 500 ms/600 s 不符（F2） |
| 统计 | 家族定义、n 的来源、BH 实现、种子作为重复测量的处理 | 表 3 依赖 | 表 3 与脚本输出不一致（F3） |
| 产物 | engine(`.plan`)、checkpoint(`.pt`)、calib、日志、manifest | 唯一能"核对"的东西 | **全缺**：0 manifest / 0 log / 无 pt / 无 plan；onnx 仅 4 数据集×2 架构（无 r50） |

## 6. ④ 一张不同型号的卡，能复现到什么程度？

**分层回答（不是二值）：**

| 层级 | 内容 | 为什么 |
| --- | --- | --- |
| **能复现（与卡无关）** | 体积比检查法的有效性；"未重训的 2:4 不免费"这一定性；"BH 后 0/18 检测不到差异"这一结论形态（前提：同 seed 重训） | 这些是被检验的**方法/关系**，不依赖具体 SM |
| **只能复现方向，不能复现数值** | FP16 > FP32（几乎所有现代 GPU 成立），但 2.94× / 2.57× / 1.39× 是 4090D 的数；ViT 在 Orin 上 1.38× 与 4090D 上 1.39× 几乎相同**属巧合**，不能当定律 | 绝对延迟由 SM/频率/带宽决定 |
| **很可能复现不出** | ViT 的 INT8 no-op（10.16.1.11 + SM 8.9 + 自建图的联合产物）；"0.91×"；边缘 1.60× / −58%（Orin Nano Super MAXN_SUPER + JetPack 6.2）；所有 p50 绝对值 | 换卡/换版本可能直接量化成功 → 中心负结果消失 |

**一句话**：一张不同型号的卡足以复现**方法**，不足以复现**发现**。若第三方只有一张卡，本文应把可检验命题写成三条可判定检查（体积比 / BH / 稀疏），而不是五条结论。

**最小复现配方（半天到一天，单卡）**：3 数据集 × 3 架构 × 1 seed →（i）建 FP32 与 INT8 引擎比体积（约 10 min）；（ii）若目标卡上 ViT 体积比 < 0.9，则本文中心负结果在该卡不成立，直接判定"不可迁移"并停止；（iii）体积比成立后再跑 300 iter 延迟与 BH（约半天）。这个顺序让第三方用最小成本先否证 M2，而不是先花一天复现出"不同的数字"。

## 7. 收口判断

三处 fatal 都是**可修的账**，不动摇骨架：边缘表 4 是真账、BH 结论跨管线稳健、no-op 检测器确有方法学价值。真正会让审稿人扣分的是"承诺交付的东西不在交付里"（F1）与"协议描述与代码不符"（F2）——这两条属于**诚信面**而非学术面，必须先修。优先级：F1 → F2 → F3 → M9/M1（措辞与硬件标识，一小时可改）→ M3/M7（补一次对照实验）。

## 附录 A · 核对脚本（可重跑，已跑通 exit=0）

```powershell
D:\Harness\pqqp-overlap\.venv\Scripts\python.exe D:\Harness\pqqp-overlap\docs\paper\repro_audit_recompute.py
# dir=...\experiments\sweep30 ; dense=81 s24=9
# first record: gpu='NVIDIA GeForce RTX 4090 D' trt='10.16.1.11' torch='2.8.0+cu128'
# r18 fp16=2.91 [2.87,2.96] int8=3.98 [3.85,4.11] / r50 2.57 [2.53,2.61] 2.94 [2.84,3.05]
# vit fp16=1.53 [1.36,1.70] int8=0.89 [0.80,0.98] / BH-significant 0/18
```

脚本：`docs/paper/repro_audit_recompute.py`（只读原始 JSON，不写项目目录）；口径与 `code/analyze_stats.py` 一致（`sp = fp32.p50/fp16.p50`、`Δacc = engine.acc − base.acc`、单样本 t、BH、INT8 家族排除 ViT）。环境：Python 3.11.9 / numpy 1.24.3 / scipy 1.15.3。
注：脚本首行输出即打印 `gpu` 字段，任何重跑都能一眼看出硬件是 4090 **D**（M9）。
