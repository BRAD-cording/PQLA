# PQQP-Overlap · 压缩顺序优势的干扰修正（TMLR 立项）

> 立项日 2026-11-26 · 状态：**S0 前件核验完成 / 实验未启动 / 命题已重构（待人工决策）**

| 项 | 值 |
| --- | --- |
| 远端正本 | `ubuntu@223.107.73.4:1606` → `/home/ubuntu/pqqp-overlap` |
| 本地副本 | `D:\Harness\pqqp-overlap` |
| 上游代码 | `upstream/PQQP`（`git clone --depth 1`，936 KB，1 commit） |
| 硬件 | 2 × RTX 4090 D（各 24564 MiB，无 NVLink）；`/` 489G 总，**仅 70G 可用** |
| 环境 | Python 3.12.3；**无 torch / 无 pip3 / 无 conda**（未装） |

## 一句话结论

你原定的切入命题——"扰动重叠时顺序优势被一个可计算的重叠度量系统修正"——**不能按原样立项**。经原文与先行工作核验：

1. **PQQP 并没有"不相交假设"这个边界**。它第 4 节末尾明确声称"Hypothesis 在不相交**与干扰**两种情形下都成立"，并称这是 "general validity"。
2. **"顺序影响重要性排序"这一机制已被 Harma et al. 2025 形式化**（"first mathematical proof that sparsity and quantization are non-orthogonal"），PQQP 只是推广了它。
3. **TMLR 明文不接受会议论文扩展版**，且不得复用已录用论文的文字/图/结果；同时把"incorrectly claim novelty over existing published work"列为拒稿理由。原方案是把"补充 PQQP 的实验"当贡献，正撞这条。

但**路线没有死**。核验发现了一个原文自己没堵上的缺口（详见 `docs/02-命题重构.md`）：

> PQQP 的单调性定理（Theorem 2）**要求 Disjoint Selectivity**；而它自己的主实验（SparseGPT/Wanda 权重级剪枝 + group 量化，`t_P < t_Q`）恰恰落在**干扰区**。干扰区的单调性只有一段**文字声称**（"Δ 只依赖剪枝、加性、与量化强度无关"），**没有定理、没有证明**；连它附录 D.6 分析反例时，前提依然写着 "Under disjoint selectivity..."。

这就是可证伪、可一句话陈述、且不与已发表材料重叠的新命题的落脚点。

## 目录

```
docs/00-前件核验.md      ← 13 条前件逐条判定（含原文引文与链接）
docs/01-文献综述.md      ← 三层脉络 + 方法谱系 + 未解问题地图 + 撞车分析
docs/02-命题重构.md      ← P1/P2/P3 + 可证伪判据 + kill criteria
docs/03-实验方案.md      ← 修正后的实验矩阵（原方案的重叠轴方向是反的）
docs/04-风险与投稿策略.md ← TMLR 硬规则、算力/磁盘预算、备选 venue
literature/              ← 检索原始产物（sources.json / coverage_findings.json / domain_map.json）
upstream/PQQP            ← 官方代码（未修改）
experiments/ code/ notes/ ← 空，待阶段二填充
```

## 三条既成事实（不可绕过）

| # | 事实 | 一手来源 |
| --- | --- | --- |
| 1 | PQQP 已被 ICLR 2026 录用 | [arXiv:2603.18426](https://arxiv.org/abs/2603.18426) · [OpenReview KWtOTMMvKU](https://openreview.net/forum?id=KWtOTMMvKU) · [GitHub](https://github.com/snudatalab/PQQP) |
| 2 | 剪枝-量化非正交已有数学证明 | [Harma et al. 2025, arXiv:2405.20935](https://arxiv.org/abs/2405.20935) |
| 3 | TMLR 拒绝会议扩展版，禁复用文字/图/结果 | [TMLR Editorial Policies](https://jmlr.org/tmlr/editorial-policies.html) |

## 下一步（需要你拍板）

| 决策 | 选项 | 建议 |
| --- | --- | --- |
| D1 命题 | A 原命题 / B 干扰项机制 / C regime 错配诊断 + 可计算预测器 | **C**（唯一同时避开两篇撞车且可证伪的） |
| D2 路线 | 理论优先 / 实验优先 | 理论优先（TMLR 评估标准是"claims 有证据"，不是刷点） |
| D3 环境 | 装 miniforge py3.10 / 直接 apt 装 torch | miniforge（torch 2.2.1 无 cp312 轮子，py3.12 直接装必失败） |
