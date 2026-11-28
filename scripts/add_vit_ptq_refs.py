"""在 Related Work 补一段 ViT PTQ 文献定位（避免"你只是没调通"的质疑）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

NEW = """**Dedicated ViT post-training quantization.** ViT quantization is an active field, and it would be wrong to read
our negative result as "ViTs cannot be quantized". H-ViT [HViT2025], for example, shows that carefully designed
symmetric, layer-wise post-training quantization with power-of-two scaling factors can bring ViT inference close to
its floating-point-scaling counterpart, precisely because earlier ViT PTQ schemes retained floating-point scaling
factors that hamper integer-only execution. A family of related methods attacks the same problem from the
recalibration and reparameterisation side. Our finding is narrower and complementary: with an off-the-shelf
TensorRT PTQ pipeline and no ViT-specific treatment, the engine may end up containing no quantized weights at all —
a failure that is invisible in the output and detectable only by inspecting the engine.

"""

anchor = "**Edge benchmarking on Jetson-class devices.**"
if anchor in s:
    s = s.replace(anchor, NEW + anchor, 1)
    print("OK  ViT-PTQ paragraph inserted")
else:
    print("MISS anchor")

# 参考文献条目
ref_anchor = "5. `[V]` K. He, X. Zhang, S. Ren, J. Sun."
new_ref = ("5. `[V]` J. Liu, J. Lai, X. Deng, C. Jiang, N. Zheng. *H-ViT: hardware-friendly post-training quantization "
           "for efficient vision transformer inference.* Autonomous Intelligent Systems 5:32, 2025. "
           "DOI: 10.1007/s43684-025-00121-0.\n")
if ref_anchor in s:
    s = s.replace(ref_anchor, new_ref + "6. `[V]` K. He, X. Zhang, S. Ren, J. Sun.", 1)
    print("OK  reference added (renumbering follows)")
else:
    print("MISS ref anchor")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
