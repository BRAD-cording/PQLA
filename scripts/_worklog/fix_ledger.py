"""修正台账：R3.7 的反引号转义、R2.6 状态改为 FIXING。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

for i, l in enumerate(L):
    if l.startswith("| R3.7"):
        L[i] = ("| R3.7 | 2:4 稀疏结论依赖未重训模型 | major | 重训模型上的稀疏对照 | "
                "`FIXED`：重训模型上 r18 **1.01–1.03×**、r50 **0.92–1.02×**（无收益）；"
                "ViT 0.68–1.81× 方差过大，**不作方向性结论**；不重训精度崩（r18 0.91→0.19）|")
    elif l.startswith("| R2.6"):
        L[i] = ("| R2.6 | \"架构决定 INT8 符号\"只测 3 个数据集 | major | 扩到 9 数据集 | "
                "`FIXING`：`batcharch9` 27 次测量进行中（另注：该 claim 已因 no-op 发现而改写）|")

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("ok")
