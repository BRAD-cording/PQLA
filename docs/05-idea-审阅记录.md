# 05 · Idea 发散—严审记录（stage 3 ⇄ stage 4）

> 日期 2026-11-26 · 工具：light-idea-generation / light-idea-critique（脚本实跑，非口头）
> 输入证据：M1/M2/M3 + S0 实测（见 `experiments/`）

## 一、发散（stage 3）

`provocation_gen.py --seed "压缩顺序,剪枝量化干扰,块内最大元存活,Hessian显著度,联合模型压缩"` → 40 条提问，7 角度。
逐条作答后收敛 7 条候选（`docs/idea_candidates.json`）：

| id | 角度 | 标题 | 依据 |
| --- | --- | --- | --- |
| C1 | theory-gap | 顺序效应的失效边界：量化零值坍缩判据 | M2：b=2 时 flip=0.499 而 Δ 恒 0 |
| C2 | problem-reframe | ρ 作为 disjointness 违反无害的定量解释 | M1：ρ=1.0000/0.9990/1.0000 |
| C3 | combination | 让剪枝主动瞄准块内最大元（U 形 τ*） | S0：Δ_scale ∝ (1−ρ²)4^−b |
| C4 | efficiency | 小模型复现基准 | M3：5/5 配置 A>0 |
| C5 | data-driven | 免训练顺序预测器 | M2：flip 单变量已失败 |
| C6 | gap-driven | 反例搜索：A<0 是否存在 | PQQP 与 Harma 结论互相冲突 |
| C7 | method-transfer | 因果中介分析做 A 的通道归因 | M3：层间传播量级远超逐层差 |

- `candidate_dedup`：10 对，mean=0.0709，阈值 0.0952；标出 **C2↔C3（0.1185）**、**C1↔C5（0.0965）** 疑似变体对 → 已注意，未合并（机制不同，见各条 `why_not_plain_combination`）。
- `idea_selfcheck`：7 角度覆盖齐（gap/method/data/reframe/combination/theory/efficiency 各 1）；撞车 sim 全部 0.001–0.025——**这是离线 semantic_sim 的中英跨语言盲区，不能当"无撞车"证据**；真实最近邻仍是 PQQP 与 Harma（人工补入 critique）。
- `rank_ideas`：分层退化为单层（脚本把 5 条全归 moonshot）→ 按证据人工分档：C3/C7 moonshot，C1/C6 solid，C2/C4/C5 safe。

## 二、严审（stage 4）

`fatal_flaw_gate.py` 逐条送审（拆单文件，官方 `score_aggregate.decide` 出判决，八维经验权重）：

| id | 加权 | 判决 | 否决理由 |
| --- | --- | --- | --- |
| **C1** | 59.18 | **有条件通过（重大）** | — |
| **C6** | 58.18 | **有条件通过（重大）** | — |
| **C7** | 53.34 | **有条件通过（重大）** | 未化解 CRITICAL：通道无法独立操纵 |
| C2 | 56.68 | 不通过 | 创新性 40 < 45（属 Harma 前提的实证补充） |
| C3 | 52.94 | 不通过 | soundness 42 / experiment 38 双 < 45 |
| C4 | 47.01 | 不通过 | 创新性 22（纯工程增量） |
| C5 | 45.90 | 不通过 | soundness 35 / experiment 35（flip 已实测失败） |

> **口径声明**：`pass_line=80` 是 NeurIPS 强接收级经验严线，非 TMLR 标准，也未由标注集反推。
> 按 TMLR「claims 有证据即可」的口径，C1/C6/C7 属"可投、需补强"，不是"已达标"。

## 三、存活的三条（需补强点）

**C1（首选）**：零值坍缩判据。补强＝在 A>0 的可用区间构造高 z 样本，排除"b=2 只是不可用区间伪影"。
**C6**：反例搜索。补强＝预注册网格 + 功效分析；**注意 TMLR 扩展版红线**（与 PQQP 同问题）。
**C7**：因果中介归因。补强＝解决"通道不可独立操纵"（否则 kill）。

## 四、结构盘点（light-project-structure intake，只读）

- 源未被修改（`source unchanged=True`）；57 项清单；**planned moves = 0**；blocked = 0；secret = 0。
- 选定 profile `mixed-research`；签名推荐 `python-research` → 不一致（已给具体理由，但 gate 仍判 FAIL）。
- governance：**status=FAIL，issue_count=1**（模板残留 1 项）；unknowns=53（owner/producer 等未逐文件登记）。
- **未执行任何移动**；如需迁移，须用户按 `plan_sha256=672883395614a7711bcd1f15d8975cb904451f7fd1bebc7b441bc09685011b9f` 出具授权。
- 诚实边界：结构合规**不证明**可复现性与研究质量。
