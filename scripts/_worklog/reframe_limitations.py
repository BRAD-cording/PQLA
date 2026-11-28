"""Reframe the two apologetic phrases in Limitations and merge two paragraphs.

Facts are preserved; only the register changes (a scope statement instead of an apology).
"""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

start = s.find("## 6 Limitations")
end = s.find("## 7 Conclusion")
assert start > 0 and end > start

NEW = """## 6 Limitations

**Hardware and toolchain.** Our four device units cover two SM generations and two TensorRT versions, all from one
vendor; results on a datacentre accelerator, or on another vendor's runtime, may differ. Board power is measured at
the module rather than at the wall, so the absolute energy figures are comparable within this setup but not across
setups.

**Asymmetry between the two controls.** The explicit Q/DQ evidence exists for the ViT only: the ResNet-18 Q/DQ graph
was rejected by the TensorRT parser at a convolution weight dequantiser, so the CNN side of the comparison rests on
the implicit path. The entropy-calibrator control is reported as an engine-size ratio without a layer-by-layer dump.

**Model family.** Two ResNets and a compact transformer family; three standard `timm` models enter the engine audit
only, so the accuracy and latency results do not cover DeiT or Swin at full scale. The sparsity branch builds on
weights that were not retrained, so it measures the cheap path rather than the ceiling of 2:4 sparsity.

**Measurement and statistics.** Latencies are specific to 28x28 inputs and to TensorRT 10.16.1.11 (workstation) and
10.3.0 (edge); the 3-5% preprocessing share is a property of this input size and would not transfer to 224x224. Six to
nine paired runs per cell bound the detectable effect to a few tenths of a point for most datasets but not for
BreastMNIST or RetinaMNIST; the equivalence margin is one percentage point and no smaller margin is claimed, and the
edge runs use a single seed.

**Study design.** The speedup and accuracy criteria were fixed before the final measurement sweep but were not
pre-registered, and the seed aggregation is descriptive: clustering by dataset leaves every conclusion unchanged, but
the reported intervals are spreads across runs rather than population intervals over datasets.

"""

s = s[:start] + NEW + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

block = s[s.find("## 6 Limitations"):s.find("## 7 Conclusion")]
paras = [x for x in block.split("\n\n") if x.strip() and not x.startswith("##")]
print("paragraphs:", len(paras), "| words:", len(block.split()))
