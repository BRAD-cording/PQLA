"""更新台账 R2.4 为 FIXED（按行号，避免字符串不匹配）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()
idx = None
for i, l in enumerate(L):
    if l.startswith("| R2.4"):
        idx = i
        break
if idx is None:
    raise SystemExit("R2.4 row not found")
L[idx] = ("| R2.4 | 延迟只测一次，无重复性方差 | major | 同配置 3 次独立构建+测量 | "
          "`FIXED`：9 组重复（3 配置 × 3 精度），**平均 CV 1.0%，最大 3.1%**；"
          "FP32/FP16/INT8 的相对关系在重复间不变 |")
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("updated line", idx + 1)
