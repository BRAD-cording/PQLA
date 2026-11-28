# 写作轮日志（stage 8，第 1 轮）

日期：2026-11-28
稿件：`docs/paper/01-draft.md`（约 4,236 词，11 节）
draft_sha256（最后一版，与 `claim_plan.json` 一致）：`e7b092c9ab1ab54e352bce3832f8fbf8d5793401b027e753e87d74d35ea4e616`

## 1. 本轮产出

| 文件 | 内容 |
| --- | --- |
| `01-draft.md` | 完整 IMRaD 初稿：摘要 / 引言 / 相关工作 / 方法 / 结果 / 讨论 / 局限 / 结论 / 声明 / 参考文献 / 附录 |
| `claim_plan.json` | `light.paper_claims.v1`，9 条 claim 逐字绑定到草稿原文并由 draft_sha256 锁定 |
| `evidence_strength.json` | `light.evidence_strength.v1`，9 条证据档 + 措辞强度 |
| `cards/C1..C9.json` | 每条 claim 的 `light.result_card.v1`（locator + 证据文件 SHA-256 + CLAIM_READY） |
| `claim_findings.json` / `claim_gate.json` | 诚信门的 `light.findings.v1` 与完整判定 |
| `citation-verification.md` | 6 篇参考文献的逐条核实记录与未做项边界 |

## 2. 机读门结果（真实 exit code）

| 门 | 命令 | 结果 |
| --- | --- | --- |
| claim 必有证据 / 过度宣称 / result-card guardrail | `claim_evidence_gate.py --draft --evidence --claim-map` | **verdict=pass，exit 0** |
| 诚信整体 lint（终稿模式） | `draft_lint.py --final --evidence --claim-map` | **PASS：无 FAIL 级问题**（仅 1 条 INFO：引用 curl 核验，已用 Crossref/arXiv 替代完成并记录） |
| 贡献三处一致 | `contribution_consistency.py --in --json` | **pass，0 处漂移** |
| 机械机检（措辞/AI 腔/被动/标点） | `mechanical_check.py --file` | 32 条，**全部为 passive_voice（29）与 passive_overuse（3）**；claim_strength/overclaim/标点均为 0 |

## 3. 本轮修掉的写作问题（都是真问题，不是凑数）

1. **3 处强断言无证据**：`proves`（体积比→证明每层整数执行）、`confirmed`（稀疏 tactic 被确认）、
   `establish`（"未确立"被误判为强断言）→ 改为"是…的证据 / 在日志中可见 / 不作断言"。
2. **过度宣称 1 处**：`confirm` 强于 moderate 证据档 → 降级为 `visible`。
3. **SOTA 邻域无数字**：`state of the art`、`best reported results` → 改为"不作竞争性精度声明 + 给出 −0.75pp（n=18）"。
4. **编辑残留**：中文批注、全角标点、代码片段里的省略号 → 全部清除（终稿不应出现工作语言混杂）。
5. **声明节缺失**：补齐 Data Availability / Ethics / Conflicts of Interest / Funding / CRediT / AI Use Disclosure。

## 4. 写作中被迫回到数字的事实

- 归一化泄漏的效应量：早期用 **n=33 的部分数据**得 +2.67pp；全量 **n=81** 实为 **+1.16pp（95%CI [+0.34,+1.98]，p=0.0064）**，
  单配置范围 −2.8pp ~ +17.5pp。草稿与台账均已改为全量值。
  **教训**：中间结果的数字不能进稿，必须等数据口全闭合后再取终值。

## 5. 需要用户处理（我无法代做）

1. **Funding / CRediT**：占位符待填。
2. **目标期刊分区与投稿要求**：JCR/Scopus 分区需用机构账号核实；作者指南（篇幅、图表上限、参考文献样式、
   AI 披露政策）决定后续排版。
3. **claim 支撑性复核**：本轮只核了引用**存在性与字段**，未核"这篇是否真的支持我这句话"——需逐篇读全文。
4. **撤稿/更正状态**：未查 Crossref `updated-by`，投稿前应补。
5. **图**：本轮未出图（表全部用 Markdown 表）。按 stage 9 需程序化生成（绝不用 AI 生图）。

## 6. 诚实边界

- 机检通过 **不等于** 论证充分。`claim_evidence_gate` 验的是"强断言有没有绑定证据档、措辞有没有超过证据档"，
  不验"结论对不对"；说服力仍需人/审稿人判断。
- 32 条被动语态告警**保留未改**：学术写作中被动是常态，逐条改会破坏行文，已按"机检形态提示、非科学错误"处理。
- 本稿的 9 条 claim 覆盖了摘要、结果与结论的主要断言，但**未穷尽**全文每句话；门的覆盖范围就是这 9 条。
