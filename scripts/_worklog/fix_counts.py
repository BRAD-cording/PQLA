"""修正 §4.2 的计数错误：CNN 单元是 6 个（3 数据集 x 2 架构），不是 9 个。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old = ("The pattern is exhaustive over our grid: **9 of 9** CNN checks quantize to 0.16–0.21, "
       "and **3 of 3** ViT checks do\nnot (ratio 1.00).")
new = ("The pattern is exhaustive over our grid: **6 of 6** CNN cells quantize (0.16–0.21), "
       "and **3 of 3** ViT cells do\nnot (ratio 1.00).")

if old in s:
    s = s.replace(old, new, 1)
    print("OK  count fix")
else:
    # 退回到按行替换
    L = s.splitlines()
    hit = False
    for i, l in enumerate(L):
        if "9 of 9" in l and "CNN" in l:
            L[i] = l.replace("**9 of 9**", "**6 of 6**").replace("CNN checks quantize to 0.16–0.21",
                                                                  "CNN cells quantize (0.16–0.21)")
            nxt = L[i + 1].replace("**3 of 3** ViT checks do", "**3 of 3** ViT cells do")
            L[i + 1] = nxt
            hit = True
            break
    if not hit:
        raise SystemExit("count sentence not found")
    s = "\n".join(L) + "\n"
    print("OK  count fix (line-based)")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
