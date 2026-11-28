# 目标期刊决策（2026-11-28）

## 结论

**首选：Journal of Real-Time Image Processing（JRTIP，Springer）**
**备选：Journal of Imaging Informatics in Medicine（JIIM，Springer/SIIM）**

**不推荐 IEEE Access**：它是强制金色 OA，无资助时 APC 是硬成本；本文又不含新型算法，溢价买不到额外认可。

## 一、为什么是 JRTIP（逐条对证据）

我不靠"影响因子高"这种理由选刊，而是对**征稿范围逐句比对**。

| JRTIP 官方范围的原文要求 | 本文对应内容 | 匹配 |
| --- | --- | --- |
| "Real-time embedded image/video processing systems"、"hardware and architecture including … **GPU** … **System-on-Chip (SoC)** implementations" | RTX 4090（GPU）+ Jetson Orin Nano Super（SoC），TensorRT 引擎构建与实测 | ✅ |
| "the detailed steps, methodology, and **trade-off analysis** required to achieve its real-time performance are not fully explored, leaving these critical … issues for those wishing to employ the algorithm" | 本文正是这套"步骤 + 方法 + 权衡"：精度阶梯、INT8 是否真生效、端到端预处理占比、10 分钟热稳态与功耗 | ✅ 几乎是本刊的征稿原文 |
| "Real-time image and video processing applications including … **biomedical imaging**" | 9 个 MedMNIST 医学影像数据集 | ✅ |
| 刊方明确："Manuscripts that do not address real-time (algorithmic, hardware, software or implementation) issues do not fall within the theme" | 全文以 p50/p95 延迟、吞吐、能耗/次为主指标 | ✅ |
| 近期已发表同工具链论文（例：*Real-time top-down pose estimation with ViTPose: compiling DARK post-processing with **TensorRT***，2026-11-16） | 同为 TensorRT + 实时约束的工程测量 | ✅ 有先例，编辑不会觉得跑题 |

**已核实的期刊事实（2026-11-28，来自 Springer 期刊页）**

| 项 | 值 |
| --- | --- |
| 出版模式 | **Hybrid**（可选订阅路径，**不强制 APC**） |
| Journal Impact Factor | **4.9（2025）**；5 年 JIF 3.3（2025） |
| 收录 | **SCIE、Scopus**、EI Compendex、INSPEC 等 |
| 篇幅 | **12 页上限（双栏，含参考文献）**——超限直接退回、不进审稿 |
| 审稿时长 | 页方称"进入审稿流程的稿件典型约 100 天"；中位"投稿到首次决定 2 天"（含大量 desk reject） |

**为什么这组指标对"无资助"的作者有利**：Hybrid 意味着可以走订阅路径发表，不必付数千美元 APC；SCIE 收录满足多数单位的考核口径。

## 二、备选 JIIM（已核实）

| 项 | 值 |
| --- | --- |
| JIF | 3.1（2025） |
| 收录 | SCIE、**MEDLINE**、Scopus、PMC |
| 出版模式 | Hybrid |
| 范围 | 医学影像信息学（PACS、远程放射、归档、临床 IT） |

**放备选的理由**：JIIM 的读者是临床影像信息学人群，本文是部署工程审计，匹配度不如 JRTIP；但若 JRTIP 以"医学临床相关性不足"退稿，JIIM 的 MEDLINE 收录对医学单位评价更友好。

## 三、我不能替你确认的两件事（必须你来做）

1. **JCR 分区（Q1/Q2）**：JCR 需机构订阅，我无访问权限；Scimago 站点本轮返回 403，无法取证。
   我能给的硬事实是 **JIF 4.9（2025）**——按 Springer 页面原文。**"Q2"这个标签请用 UUM 图书馆的 JCR 账号确认**，
   并注意分区取决于**学科类别**（同一刊在不同类别可能 Q1 也可能 Q2）。
2. **OA 选项的具体 APC 金额**：页面未在本轮抓取范围内明确列出；若走订阅路径则不产生费用。

## 四、若投 JRTIP，稿件要做的三处调整

| 调整 | 原因 | 工作量 |
| --- | --- | --- |
| **压到 12 页双栏** | 硬性门槛，超页直接退回 | 中：现稿约 4,236 词 + 5 表 + 附录，需合并表 2/表 4、附录转补充材料 |
| **把"实时约束"提到摘要与引言首位** | 本刊只收实时相关问题 | 小：改 2 段 |
| **补一节"部署决策流程"作为可操作产出** | 本刊读者是工程师，要能拿去用 | 小：讨论节已有雏形，提升为独立小节 |

## 五、判定口径（诚实）

- 以上"适合"判断基于**征稿范围原文 + 已发表同类论文 + 已核实指标**，不是接受概率预测；
- 我没有 JRTIP 的接受率、审稿人偏好等内部数据，不做"80% 中稿"这类承诺；
- 若三个月内未进入审稿流程（desk reject），按备选顺序转投 JIIM，不必重写——两刊都接受工程测量类稿件。
