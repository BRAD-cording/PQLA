"""刷新台账统计块（第 24 轮：全部 critical/major 已关闭）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

start = None
for i, l in enumerate(L):
    if l.startswith("## 当前统计"):
        start = i
        break
if start is None:
    raise SystemExit("stats block not found")

# 找到该节结束（下一个 ## 或文件尾）
end = len(L)
for j in range(start + 1, len(L)):
    if L[j].startswith("## "):
        end = j
        break

new = [
    "## 当前统计（第 24 轮 · 全部 critical/major 已关闭）",
    "",
    "| 状态 | 数量 | 明细 |",
    "| --- | ---: | --- |",
    "| **critical OPEN** | **0** | — |",
    "| **major OPEN/FIXING** | **0** | — |",
    "| FIXED | 16 | R1.1–R1.4, R1.6, R1.8, R2.1, R2.2, R2.4–R2.6, R3.1, R3.4, R3.6, R3.7, N1 |",
    "| LIMIT（已写披露 docs/16） | 6 | R1.5, R1.7, R2.3, R3.2, R3.3, R3.5 |",
    "",
    "**说明**：LIMIT 项均为「已披露且论证过的边界」——单设备、板级功耗、模型族有限、",
    "非事前注册准则、TensorRT 版本差异——不构成未解决的方法学缺陷。",
]
L[start:end] = new
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("stats block refreshed")
