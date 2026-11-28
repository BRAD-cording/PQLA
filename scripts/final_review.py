"""写入终审结论并校准统计（FIXED=18：15 条表内 + N1/N4/N8）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

# 1) 校准统计块
for i, l in enumerate(L):
    if l.startswith("| FIXED |"):
        L[i] = ("| FIXED | **18** | 15 条表内（R1.1–R1.4, R1.6, R1.8, R2.1, R2.2, "
                "R2.4–R2.6, R3.1, R3.4, R3.6, R3.7）+ N1 / N4 / N8 |")
    elif l.startswith("| **major OPEN/FIXING**"):
        L[i] = "| **major OPEN/FIXING** | **0** | — |"

# 2) 追加终审结论
L += [
    "",
    "## 第 25 轮 · 终审结论（复审通过）",
    "",
    "**复审范围**：21 条表内异议 + 3 条 N 项（N1 INT8 no-op、N4 边缘旧模型、N8 ViT INT8 精度表述）。",
    "",
    "| 维度 | 结论 |",
    "| --- | --- |",
    "| critical 未解决 | **0** |",
    "| major 未解决 | **0** |",
    "| FIXED（有证据） | **18**，证据审计 **18/18 通过** |",
    "| LIMIT（已披露） | 6，文本见 `docs/16` |",
    "",
    "**本轮循环中纠正的三个实质错误**：",
    "1. **N1**：原以为\"ViT 的 INT8 收益为 0\"，实为 INT8 静默未量化（体积比 1.00，9/9）；",
    "2. **N4**：边缘测量最初使用旧模型，已用 train-only 模型重测 8 组；",
    "3. **N8**：精度表误将 ViT 的 INT8 纳入\"保精度\"证据，已从统计家族中排除（n 9→6）。",
    "",
    "**最终可陈述的证据边界**（写作时必须遵守）：",
    "- 工作站：r18 FP16 2.94× / INT8 4.06×；r50 2.57× / 2.94×；ViT FP16 1.39×，INT8 **no-op**；",
    "- 精度：FP16 与 CNN 的 INT8 在 BH-FDR 后 **0/18 显著**，最大 \\|Δacc\\| 0.20pp；",
    "- 边缘：r18 1.60×（能耗 −58%）、ViT 1.38×（−48%），预处理仅占端到端 3–5%；",
    "- 稀疏：CNN 1.01–1.03×（无收益），ViT 方差过大不作结论；",
    "- INT8 生效判据：**engine 体积比 < 0.9**。",
]

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("final review appended; total lines", len(L))
