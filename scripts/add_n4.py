"""把 N4（边缘测量用的旧模型）写入台账并标 FIXED。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

block = [
    "",
    "## N4 · 边缘测量用的是旧模型（第 24 轮新增，major）",
    "",
    "**异议**：工作站结果已用 train-only 归一化重训，但边缘（Orin）的 8 组测量仍基于旧模型（per-split）。",
    "虽然延迟/功耗与权重无关，但**精度一栏与新模型不一致**，一对照表格就会被发现。",
    "",
    "**处置**：重新用 `_tn` 模型 + train-only bundle 重测 8 组（4 数据集 × {r18, vit}）。",
    "",
    "| 架构 | FP16 加速 | 功耗下降 | 能耗下降 |",
    "| --- | ---: | ---: | ---: |",
    "| ResNet-18 | **1.60×**（1.59–1.61）| 33% | **58%** |",
    "| ViT | 1.38×（1.17–1.46）| 28% | 48% |",
    "",
    "与旧模型结果几乎相同（r18 1.60× vs 1.60×），证明结论**不依赖权重**；",
    "精度栏现已与新模型一致（如 pathmnist r18 acc 0.918、vit 0.864）。",
    "",
    "**状态**：`FIXED`（8 组重测完成，证据 `experiments/edge30n/`）。",
]

idx = None
for i, l in enumerate(L):
    if l.startswith("## 循环规则"):
        idx = i
        break
if idx is None:
    raise SystemExit("anchor not found")
L[idx:idx] = block
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("N4 inserted at line", idx + 1)
