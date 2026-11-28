"""加入 N8（ViT INT8 的精度表述错误）并标 FIXED。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

block = [
    "",
    "## N8 · ViT 的 INT8 精度表述（第 24 轮新增，major）",
    "",
    "**异议**：精度表中包含 ViT 的 INT8 行（Δacc≈0）。但该引擎未量化（体积比 1.00），",
    "把它算进\"INT8 保持精度\"的证据是**错误表述**——真实含义是\"从未量化\"。",
    "",
    "**处置**：",
    "1. `analyze_stats.py` 在精度家族中**排除 no-op 架构（ViT）的 INT8 配对**，",
    "   INT8 的 n 由 9 降为 **6**（仅 CNN）；",
    "2. 终版表 1 给 ViT 的 INT8 行加 **⚠️ no-op** 标注，并附说明\"不代表 INT8 的收益\"；",
    "3. 端到端与热稳态改用 train-only 新模型重测（4 数据集），消除\"边缘用旧模型\"的不一致。",
    "",
    "**状态**：`FIXED`（分析器、表格、边缘重测三处已改）。",
]

idx = None
for i, l in enumerate(L):
    if l.startswith("## 循环规则"):
        idx = i
        break
L[idx:idx] = block
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("N8 inserted at", idx + 1)
