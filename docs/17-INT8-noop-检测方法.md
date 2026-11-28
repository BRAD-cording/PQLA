# 17 · INT8 "静默 no-op" 检测方法（可用于论文方法节）

## 1. 问题

报告"INT8 加速 X×"之前，必须先证明 **INT8 真的启用了**。TensorRT（以及类似的图编译器）在以下情况会**静默地**不量化，而仍正常完成构建、正常推理、不报错：

- 某些张量缺校准动态范围 → 消费它的层回退；
- 层的形状/算子不适合 INT8 tactic → 选择 FP32 tactic；
- 量化参数齐全但 INT8 tactic 在该形状下更慢 → 仍选 FP32。

**这些情况下，"INT8 版"与"FP32 版"性能接近，容易被误读为"该架构不吃 INT8 的收益"。**

## 2. 判据（推荐按顺序）

| 判据 | 可靠性 | 说明 |
| --- | --- | --- |
| **engine 体积比 = INT8引擎 / FP32引擎 < 0.9** | **高（必要条件）** | 权重若未被量化，体积不可能显著下降。**本节的推荐主判据** |
| 输出差异 max\|Δlogit\| > 1e−2 | 中 | 可被 tactic 累加顺序差异污染；ViT 实测可低至 5.7e−4 甚至 0 |
| 构建日志含 `Missing scale and zero-point` | 低（仅线索） | 可能出现该告警但仍有量化；也可能有 scale 但依然不量化 |

**结论：体积比是必要条件；输出差异与日志只能作辅助，不能单独判"已量化"。**

## 3. 证据（本项目实测，n=9 + 复测）

| 数据集 | 架构 | max\|Δlogit\| | 体积比 | 判定 |
| --- | --- | ---: | ---: | --- |
| path / oct / blood | ResNet-18 | 0.17 – 2.52 | **0.16**（三次一致） | 已量化 |
| path / oct / blood | ResNet-50 | 0.38 – 3.74 | **0.21**（三次一致） | 已量化 |
| path / oct / blood | ViT（6 层, d=192） | **0.0 – 1.3e−3** | **1.00**（三次一致） | **未量化** |

**重训后复测（排除权重特例）**：

| 模型 | 体积比 | Δlogit | 判定 |
| --- | ---: | ---: | --- |
| pathmnist ViT（train-only 归一化重训） | **1.0004** | **0.0** | 未量化 |
| pathmnist ResNet-18（同条件） | **0.159** | 0.96 | 已量化 |

**反例意义**：ViT 的 Δlogit 小到 0，若只看输出差异会判"量化了但影响极小"；
体积比 1.00 才揭示"权重一个都没量化"。

## 4. 复现命令

```bash
# 1) 构建 FP32 与 INT8 引擎并比较输出与体积
python code/verify_int8.py --data pathmnist --arch vit \
    --ckpt checkpoints/pathmnist_vit_s0_i28_e30_tn.pt \
    --out experiments/verify/noop_tn_pathmnist_vit.json

# 2) 汇总为判定表
python code/summarize_noop.py
```

脚本输出字段：`fp32.bytes`、`int8.bytes`、`max_abs_diff`、`top1_agreement`。
判定：`int8.bytes / fp32.bytes < 0.9`。

## 5. 对文献的意义

已知的跨设备研究报告了 INT8 收益符号随硬件 ISA 变化（Is INT8 Portable?, 2026）；
本方法补上另一类失败：**同一设备、同一运行时下，INT8 可能根本没有被应用**。
建议任何报告 INT8 加速的工作同时给出 **engine 体积比**，否则无法区分
"量化后无收益"与"未量化"。

## 6. 局限

- 体积比只证明"权重被量化"，不证明"每层都用 INT8 kernel"；
- 对小模型，engine 体积可能被非权重段（plugin、workspace 常量）稀释，
  此时应附加"输出差异 + 逐层日志"两条辅助证据；
- 本方法针对 TensorRT；其他运行时需替换为等价的体积/精度检查。
