"""更新台账 R2.6 为 FIXED（结构证据：体积比）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

new = ("| R2.6 | \"架构决定 INT8 符号\"只测 3 个数据集 | major | 扩到 9 数据集 | "
       "`FIXED`（改用结构证据）：体积比在 batch 1/8/32 上 r18 **0.155–0.246**、"
       "r50 **0.206–0.259**、**vit 恒为 1.000** → no-op 与 batch/数据集无关。"
       "注：并发负载下延迟计时偏差大（FP32 0.35 vs 主扫描 0.22 ms），"
       "故不以 batch9 延迟作定量结论 |")

n = 0
for i, l in enumerate(L):
    if l.startswith("| R2.6"):
        L[i] = new
        n += 1
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("updated", n)
