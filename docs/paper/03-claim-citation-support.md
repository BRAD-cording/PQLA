# 引用支撑性复核（claim ↔ citation support）

日期：2026-11-28 ｜ 范围：初稿 `01-draft.md` 中全部 6 篇学术引用

> 与 `citation-verification.md` 的分工：那份核**存在性与字段**；这份核**"这篇文献是否真的支持我这句话"**。
> 判据按 citation 阶段约定：`SUPPORTS` / `PARTIAL` / `RELATED_ONLY` / `UNSUPPORTED` / `REVIEW_REQUIRED`，
> 并记录 `access` 层级。**摘要级支撑（ABSTRACT_ONLY）不等于全文级支撑**。

| # | 文献 | 稿件中的断言 | 证据层级 | 判定 | 依据（原文可核） |
| --- | --- | --- | --- | --- | --- |
| 1 | Kim et al. 2026（PQQP） | 形式化压缩顺序问题；提出 Progressive Intensity Hypothesis（弱扰动先行）；给出"一种顺序的相对收益随两种顺序的性能差距增大"的理论结果 | **ABSTRACT（全文摘要）** | **SUPPORTS** | 摘要原文：`introduce the Progressive Intensity Hypothesis, which states that weaker perturbations should precede stronger ones` + `theoretical guarantees showing that the relative benefit of one order increases with the underlying performance gap` |
| 2 | Shin 2026（Is INT8 Portable?） | ①INT8 加速符号由 CPU 点积 ISA 决定（有 VNNI 快、无则慢）；②INT8 输出跨整型核不可移植（958–965/1000）；③某厂商 NPU 上自带 QDQ 图静默失败（精度 0.75→0.005） | **ABSTRACT（全文摘要）** | **SUPPORTS** | 摘要原文三条依次为：`The sign of the INT8 speedup is set by the CPU's dot-product ISA`、`INT8 predictions agree ... 958-965/1000`、`a bring-your-own QDQ graph fails silently on one NPU (external scales ignored, accuracy 0.75 -> 0.005)` |
| 3 | Szegedi et al. 2026（IEEE Access） | "reports a comparative study of neural-network performance on the NVIDIA Jetson Orin Nano" | **METADATA（题录 + 参考文献表）** | **SUPPORTS（题录级，仅限该措辞）** | 题名原文即 `A Comparative Study of Neural Network Performance on the NVIDIA Jetson Orin Nano` |
| 4 | Yang et al. 2023（MedMNIST v2） | 9 个标准化 28×28 子集、官方划分；作为基线对照的 ResNet-18/50 精度 | **ABSTRACT + 项目官网基准表** | **SUPPORTS** | Crossref 摘要：`pre-processed into a small size of 28×28`、`standard train-validation-test splits`；medmnist.com Benchmarking 表给出 ResNet-18 (28) / ResNet-50 (28) 的 ACC 列 |
| 5 | He et al. 2016（ResNet） | 我们用的是 ResNet-18 / ResNet-50 架构 | **METADATA** | **SUPPORTS（定义性引用）** | 仅用于指明架构出处，不承载任何结果断言 |
| 6 | Dosovitskiy et al. 2021（ViT） | 我们的紧凑 ViT 受该架构启发 | **METADATA** | **SUPPORTS（定义性引用）** | 同上 |

## 本轮因此做的实质修改（不是走形式）

**Szegedi 那条被收窄了。** 初稿写的是"compares neural-network families (**including YOLO variants and ResNet
backbones**), including TensorRT and ONNX Runtime paths, and reports **throughput/latency trade-offs**"。

问题在于：这些具体内容我是**从其参考文献表推测**的（该表里出现 YOLOv8 文档、ResNet 的 CVPR DOI），
**没有读到正文**。按纪律，推测不能当依据。已改为题名可支撑的最小表述。

**这是本轮最重要的一次自我纠正**：如果留原句，审稿人只要翻一眼原文发现"没比较 YOLO"，就是一条
**过度引用**的硬伤；而它恰恰出现在 Related Work，代价最大。

## 未完成项（诚实边界）

1. **全部为摘要级或题录级，无一达到全文定位符级**（页码/段落）。若要升级到 `SUPPORTS@FULLTEXT`，须逐篇读全文并对齐到具体段落；
2. 3 条 `METADATA` 级引用只承载**定义性或题名级**断言，不得在后续改稿中被扩展成结果断言（改稿时需回查本表）；
3. 未核**引用方向**（是否我引用了反例却没提）、未核**该文是否已被更正/撤稿**；
4. 未做 BibTeX/CSL 字段规范化。
