"""在修订台账追加第二轮（出图 + 压缩）记录。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\04-revision-log.md"
s = io.open(P, encoding="utf-8").read()

ADD = """

---

# 第二轮：出图与 JRTIP 版压缩（同一日）

## 一、交付的三张图（程序化生成，无 AI 生图）

| 图 | 内容 | 回应的质疑 |
| --- | --- | --- |
| **Fig. 1** | 三架构 FP16/INT8 加速比，95% CI，零基线；ViT INT8 加星号标注"未量化" | 读者一眼看出"哪一级真的兑现" |
| **Fig. 2** | engine-size ratio vs max\\|Δlogit\\| 散点（symlog），0.9 阈值线，两簇完全分离 | 专家 M11："核心负结果没有图" |
| **Fig. 3** | ViT 的 INT8/FP32 延迟比值分布（27 次），中位 0.994 vs 均值 0.911 | 专家 F2："均值掩盖了分布" |

**制图纪律**：Okabe-Ito 色盲安全；柱图零基线；误差棒标 95% CI + n；柱形同时用填充/斜线做冗余编码（黑白可辨）；
矢量 PDF + 300 dpi PNG；全部由 `code/make_figures.py` 生成。

**渲染后实际查看（render-then-look）**：三张图各看了 2–3 轮，修掉了——图例压数据、阈值标签被顶边裁切、
`Δlogit=0` 导致的大片空白（改 symlog）、Fig. 3 脚注被裁切/两行重叠、数值标签与箭头相撞（改星号+脚注）。
**没有"写完代码就算完"**。

## 二、12 页压缩（第 1 步）

| 动作 | 结果 |
| --- | --- |
| 附录 A（artifact inventory）移出正文 | 转 `supplementary-artifacts.md`，正文留一句指引 |
| 正文规模 | ~4,717 English words（含图注），预期落在 12 页双栏以内；**确切页数需 LaTeX 编译后确认** |

**未做**：真正的排版级压缩（合并表 2/表 4、压缩 §2 Related Work）。原因：合并表格会破坏 claim 绑定与图注编号，
应放在 LaTeX 排版阶段一次做完，而不是在 Markdown 里反复改。

## 三、门状态（压缩后重跑）

`claim_evidence_gate` **pass**（draft_sha256 `27b70609832e...`）；`draft_lint --final` **PASS**。

## 四、仍开放的 P1（下一轮）

1. ViT 拓扑矩阵（patch/depth/dim/pooling）——F1 的唯一真正关法；
2. 同卡跑 TRT 10.3，解耦设备与运行时版本——F3；
3. TOST 等价性检验；锁频重测。
"""

s = s.rstrip() + ADD
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("revision log appended")
