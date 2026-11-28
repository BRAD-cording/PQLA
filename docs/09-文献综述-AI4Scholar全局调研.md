# 09 · AI4Scholar 全局调研（研究对象：压缩顺序 / 剪枝-量化交互，落点医学影像）

> 2026-11-26 · 工具：dsh-ai4scholar 0.7.1 · 花费 3 积分（arXiv 免费 + Semantic Scholar 2 次 + PubMed 1 次）
> 覆盖源：arXiv（免费）、Semantic Scholar、PubMed；**未覆盖** Google Scholar / WoS / Scopus / CNKI（订阅墙）

## 一、五簇文献（按"它们各自回答了什么问题"分，不按时间堆）

### A 簇 · 顺序 / 流水线（我们最初的落点）
| 工作 | 出处 | 它做了什么 |
| --- | --- | --- |
| Prune-then-Quantize or Quantize-then-Prune? | ICLR 2026 · arXiv:2603.18426 | 形式化"压缩顺序优化"，提出渐进强度假设 |
| Prune-Quantize-Distill: An Ordered Pipeline | IJCNN 2026 · 10.1109/ijcnn69854.2026.11728579 | 三算子有序流水线 |
| Pipeline of Pruning, KD, Quantization | J. Electr. Eng. Technol. 2025 · 10.1007/s42835-025-02541-7 | 剪枝→蒸馏→量化流水线 |
| A Comparative Study of Sequential Techniques | TENSYMP 2026 · 10.1109/TENSYMP68909.2026.11704004 | **系统比较 4 种顺序流水线（含 PQ）** |
| Towards Optimal Layer Ordering | DSP 2025 · 10.1109/DSP65409.2025.11074798 | 层序优化（不是算子序） |

**判读**：顺序这件事，2025–2026 已有 5 篇在做，且已有"系统性比较顺序流水线"的论文。**我们最初的"顺序审计"位已经被占。**

### B 簇 · 联合训练 / 协同优化
| 工作 | 出处 | 它做了什么 |
| --- | --- | --- |
| Two-phase collaborative training for joint pruning & quantization | Neural Networks 2025 · 10.1016/j.neunet.2025.108506 | 两阶段协同训练 |
| Automatic Joint Structured Pruning and Quantization | CVPR 2025 · 10.1109/CVPR52734.2025.01419 | 自动联合（解决多阶段工程复杂度） |
| Markov-PQ: Joint Pruning-Quantization via Learnable Markov Chain | IEEE TCSVT 2024 · 10.1109/TCSVT.2024.3437182 | **显式解释两者交互机制**（首个可解释） |
| CoDeQ: Dead-Zone Quantizer | arXiv:2512.12981 | 可学习死区宽度直接控稀疏度 |
| PIC-PQ: Physics Inspired Criterion | arXiv:2312.00851 | 物理类比（弹性动力学）的统一准则 |
| Unified Model Compression via One-Order Quantization Decomposition | ICVRV 2025 · 10.1109/ICVRV67992.2025.00168 | 量化分解 |

**判读**：**"交互机制"这个位置也被 Markov-PQ 占了**（2024，TCSVT）。我们若写"我们发现交互机制"，是撞车；只能写"我们测量其在医学域的表现"。

### C 簇 · 非正交性理论（我们的理论对手）
| 工作 | 出处 | 它做了什么 |
| --- | --- | --- |
| Effective Interplay between Sparsity and Quantization | arXiv:2405.20935 | 首个非正交性数学证明 |
| PQQP | ICLR 2026 | 推广为单调性假设 |

### D 簇 · 垂直域压缩审计 / 基准（我们现在的落点）
| 工作 | 出处 | 它做了什么 |
| --- | --- | --- |
| A Benchmark Study of NN Compression for Hyperspectral Image Classification | arXiv:2603.04720 | **垂直域（遥感）压缩基准**——格式先例 |
| Efficiency-Performance Trade-offs in Speaker Diarization | arXiv:2606.14030 | 垂直域剪枝+量化权衡 |
| FairQuant: Fairness-Aware Mixed-Precision Quantization for Medical Image Classification | arXiv:2602.23192 | 医学影像 + 混合精度量化 + 公平性 |
| Hierarchical Spatio-Channel Clustering for Efficient Model Compression in Medical Image Analysis | arXiv:2604.23375 | 医学影像低秩压缩 |
| Post-Training Quantization for 3D Medical Image Segmentation: A Practical Study | arXiv:2501.17343 | 3D 医学分割 PTQ 实测 |
| Density-Aware Calibration for Resource-Efficient Medical VLMs (CoreCalib) | arXiv:2611.00684 | 医学 VLM 校准集 |
| Retention-Constrained PTQ of Cellpose-SAM | arXiv:2609.21038 | 干细胞显微分割压缩的保留准则 |

**判读**：**医学影像压缩本身很热闹，但全部集中在"单算子"（量化/低秩/校准）。没有一篇问"剪枝×量化的顺序"。** 这是唯一还空着的格。而"垂直域基准"这个格式已有先例（hyperspectral 2026），说明可发。

### E 簇 · 零值坍缩 / 死区（我们实测到的机制）
- CoDeQ（arXiv:2512.12981）：死区宽度可学习 → **零值率是设计变量，不是数据集属性**。
- 我们的实测：2-bit 时 A 精确为 0（量化已把小权重压成零，剪枝变冗余）。

**判读**：机制上我们与 CoDeQ 同源但方向相反——他们把零值率当旋钮，我们观测到它吞掉顺序效应。**这可以是 related work 里的一句"我们的观察与 CoDeQ 的设计动机一致"，但不能当贡献。**

## 二、我们项目的真实位置（delta 表）

| 相对谁 | 我们的 delta | 是否够 |
| --- | --- | --- |
| PQQP / Harma | 在医学影像上复现/证伪其顺序优势 | 弱（属验证） |
| TENSYMP 顺序流水线比较 | 我们做医学域 + FDR 校正 + 多数据集 | 中（域不同） |
| Markov-PQ 交互机制 | 无机制贡献 | 无 |
| 医学单算子压缩 | 唯一问"顺序"的 | **强（但结果为零）** |
| Hyperspectral 基准 | 格式相同，域不同 | 中 |

## 三、结论（与实验判定合并）

1. **实验**：9 个 cell，BH-FDR 后 **0/9 显著**；OCT 正向 5/5（q=0.078）、path-ViT 负向 0/5（q=0.078）——方向稳定但过不了线。
2. **文献**：顺序/交互/联合优化三个位置全被占；医学域只剩"顺序"这一个空格，而我们的结果是零。
3. **可发形态**：**"医学影像上压缩顺序是否值得调？一个 9 数据集的审计"** —— 负结果 + 实践指南 + 可复现管线，投应用型 Q2（如 Biomedical Signal Processing and Control / Journal of Digital Imaging）。
4. **不可发形态**：任何声称"顺序优势存在且可预测"的正面结论——数据不支持。

## 四、覆盖诚实声明
- Semantic Scholar / PubMed 各检索 1 次，结果页显示 235 / 653 条，未逐条筛选；
- 未覆盖 Google Scholar / WoS / Scopus / CNKI / JCR；
- 因此本调研**不能声称"查全"**，只能声称"在上述源与检索式下未发现医学域的顺序审计"。
