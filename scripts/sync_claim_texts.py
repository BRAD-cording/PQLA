"""同步 claim 文本到修订后的草稿：C2 / C3 / C9。"""
import io

P = r"D:\Harness\pqqp-overlap\scripts\build_claim_plan.py"
s = io.open(P, encoding="utf-8").read()

reps = [
    # C2 计数与标签
    ('"The pattern is exhaustive over our grid: **9 of 9** CNN checks quantize to 0.16\\u20130.21, "',
     '"The pattern is exhaustive over our grid: **6 of 6** CNN cells quantize (0.16\\u20130.21), "'),
    ('"and **3 of 3** ViT checks do not (ratio 1.00).",',
     '"and **3 of 3** ViT cells do not (ratio 1.00).",'),
    # C3 句号位置变化
    ('"**BH-FDR: 0 of 18 comparisons survived correction.**",',
     '"**BH-FDR: 0 of 18 comparisons survived correction** (smallest q = 0.835).",'),
    # C9 摘要口径
    ('"for our ViT it **does not quantize at all** \\u2014 the engine size is unchanged "\n     "(ratio 1.00 in 9 of 9 dataset\\u2013architecture checks, and at batch 1/8/32)",',
     '"for the single compact ViT topology we trained it **does not quantize at all** \\u2014 the engine size is "\n'
     '     "unchanged in every dataset and batch-size cell we checked, and a layer-by-layer inspection finds **no INT8 "\n'
     '     "tensors in the engine**.",'),
]

for a, b in reps:
    if a in s:
        s = s.replace(a, b)
        print("OK  ", a[:60].replace("\n", " "))
    else:
        print("MISS", a[:60].replace("\n", " "))

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("written")
