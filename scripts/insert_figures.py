"""把三张图插入草稿：图注 + 正文引用。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

FIG3 = """
![Figure 1](figures/fig3_speedup.png)

**Figure 1. Precision ladder on the RTX 4090 (batch = 1).** Mean speedup over FP32 with 95% confidence intervals over
27 runs per architecture (9 datasets × 3 seeds). Bars start at zero; error bars are 95% CIs. The asterisk marks the
ViT INT8 bar: its engine is FP32-only (ratio 1.00), so the value reflects the absence of quantization rather than an
INT8 gain.
"""

FIG1 = """
![Figure 2](figures/fig1_noop_scatter.png)

**Figure 2. Whether INT8 was applied, per dataset and architecture.** Each marker is one (dataset, architecture)
pair: horizontal axis is the engine-size ratio (INT8/FP32), vertical axis the maximum absolute logit difference
between the two engines (symmetric-log scale; a marker at the bottom corresponds to an exactly zero difference).
The dashed line marks the decision threshold of 0.9. The two clusters are fully separated: CNN engines shrink to
0.16–0.21 and change their outputs, while the ViT engines stay at 1.00 and change nothing.
"""

FIG2 = """
![Figure 3](figures/fig2_vit_ratio.png)

**Figure 3. Latency ratio of the ViT "INT8" engine relative to its FP32 engine, over 27 configurations.** The
distribution is centred on 1.0 (median 0.994), which is what two engines performing the same computation produce.
The mean (0.911) is pulled down by a minority of builds in which the INT8-flagged engine ran slower, consistent with
tactic selection or thermal contention rather than with quantized computation.
"""

# 插入 Fig 1（§4.1 表 1 之后）
anchor1 = "Two observations. First, FP16 is a large"
if anchor1 in s:
    s = s.replace(anchor1, FIG3.strip() + "\n\n" + anchor1, 1)
    print("OK  fig1 inserted")
else:
    print("MISS fig1 anchor")

# 插入 Fig 2（§4.2 表 2 之后、"The pattern is exhaustive" 之前）
anchor2 = "The pattern is exhaustive over our grid"
if anchor2 in s:
    s = s.replace(anchor2, FIG1.strip() + "\n\n" + anchor2, 1)
    print("OK  fig2 inserted")
else:
    print("MISS fig2 anchor")

# 插入 Fig 3（§4.2 分布段之后）
anchor3 = "**Why the mean is misleading.**"
if anchor3 in s:
    s = s.replace(anchor3, FIG2.strip() + "\n\n" + anchor3, 1)
    print("OK  fig3 inserted")
else:
    print("MISS fig3 anchor")

# 正文补引用
pairs = [
    ("Two observations. First, FP16 is a large",
     "Two observations (Fig. 1). First, FP16 is a large"),
    ("The pattern is exhaustive over our grid",
     "The pattern is exhaustive over our grid (Fig. 2)"),
    ("Across the 27 ViT configurations the INT8/FP32",
     "Across the 27 ViT configurations (Fig. 3) the INT8/FP32"),
]
for a, b in pairs:
    if a in s:
        s = s.replace(a, b, 1)
        print("OK  cite:", b[:40])
    else:
        print("MISS cite:", a[:40])

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("written")
