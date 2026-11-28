"""Structural revision: expanded references (Springer style + DOI), 3 contributions,
5 limitations, pipeline figure inserted as Fig. 1 with renumbering."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# ---------------- 1) figure renumbering ----------------
s = s.replace("**Figure 3. Latency ratio of the ViT", "**Figure 4. Latency ratio of the ViT")
s = s.replace("![Figure 3](figures/fig2_vit_ratio.png)", "![Figure 4](figures/fig2_vit_ratio.png)")
s = s.replace("**Figure 2. Whether INT8 was applied", "**Figure 3. Whether INT8 was applied")
s = s.replace("![Figure 2](figures/fig1_noop_scatter.png)", "![Figure 3](figures/fig1_noop_scatter.png)")
s = s.replace("**Figure 1. Precision ladder on the RTX 4090", "**Figure 2. Precision ladder on the RTX 4090")
s = s.replace("![Figure 1](figures/fig3_speedup.png)", "![Figure 2](figures/fig3_speedup.png)")
s = s.replace("Two observations (Fig. 1).", "Two observations (Fig. 2).")
s = s.replace("The pattern is exhaustive over our grid (Fig. 2)", "The pattern is exhaustive over our grid (Fig. 3)")
s = s.replace("Across the 27 ViT configurations (Fig. 3)", "Across the 27 ViT configurations (Fig. 4)")

# ---------------- 2) insert pipeline figure as Fig. 1 ----------------
FIG1 = """
![Figure 1](figures/fig0_pipeline.png)

**Figure 1. Study design and measurement pipeline.** Each stage is executed by scripts that emit raw JSON, from which
every table in this paper is regenerated. The verification stage is inserted deliberately: an INT8 result is only
interpreted after the engine-size ratio and the per-layer data types have been inspected.
"""
anchor = "## 2 Related Work"
if "figures/fig0_pipeline.png" not in s:
    s = s.replace(anchor, FIG1.strip() + "\n\n" + anchor, 1)
    print("pipeline figure inserted")

# ---------------- 3) contributions 5 -> 3 ----------------
start = s.find("Our contributions are:")
end = s.find("---", start)
NEW_CONTRIB = """Our contributions are three.

1. **A reproducible ladder audit.** 81 workstation runs (9 datasets × 3 architectures × 3 seeds) plus a 2:4 sparsity
   control, repeated engine builds for the latency subset, and the same audit re-executed on four device units
   (two RTX 4090 D, one RTX 4060 Laptop, one Jetson Orin Nano Super) under two TensorRT versions.
2. **A negative result with a mechanism, and a check that costs nothing.** INT8 does not quantize any of the eleven
   vision transformers we built: engine size is unchanged, a layer-by-layer inspection finds no INT8 tensors, and the
   behaviour reproduces across devices and runtime versions, while the same pipeline quantizes both ResNets. We
   propose the engine-size ratio as a necessary precondition for interpreting any INT8 latency number.
3. **An accuracy statement that is stated as what it is.** No comparison survives Benjamini–Hochberg correction, and
   a pre-specified equivalence test places 17 of 18 cells within one percentage point; we report this as equivalence
   at a stated margin, not as proof of zero change. Edge and energy measurements complete the ladder.

"""
s = s[:start] + NEW_CONTRIB + s[end:]

# ---------------- 4) limitations 8 -> 5 ----------------
lstart = s.find("## 6 Limitations")
lend = s.find("## 7 Conclusion")
NEW_LIM = """## 6 Limitations

**Hardware and toolchain.** Four device units covering two SM generations and two TensorRT versions, all from one
vendor; no datacentre-class accelerator was available, and different runtimes may reorder our conclusions. Board
power is measured at the module rather than the wall, so absolute energy figures are not comparable across setups.

**Model family.** Two ResNets and a compact transformer family; we add three standard `timm` models for the engine
audit only, so the accuracy and latency results do not cover DeiT or Swin at full scale. No retrained 2:4 model was
produced, so the sparsity section is a cheap-path control rather than a verdict on sparsity.

**Measurement scope.** Latencies are specific to 28×28 inputs and to TensorRT 10.16.1.11 (workstation) and 10.3.0
(edge); preprocessing's 3–5% share is a property of this input size, and would not transfer to 224×224.

**Statistical scope.** Six to nine paired runs per cell bound the detectable effect to a few tenths of a point for
most datasets but not for BreastMNIST or RetinaMNIST; the equivalence margin is one percentage point, and no
smaller margin is established. Edge runs use a single seed.

**Study design.** The speedup and accuracy criteria were settled after a 10-epoch pilot rather than pre-registered,
and the seed aggregation is descriptive: clustering by dataset leaves every conclusion unchanged, but the reported
intervals are spreads across runs, not population intervals over datasets.

"""
s = s[:lstart] + NEW_LIM + s[lend:]

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("draft rewritten")
