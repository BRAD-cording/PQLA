"""Rewrite Related Work so every listed reference is actually cited."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

start = s.find("## 2 Related Work")
end = s.find("## 3 Methods")

NEW = """## 2 Related Work

**Compression order and joint compression.** [1] formalises the ordering problem in joint compression and proposes
the Progressive Intensity Hypothesis: weaker perturbations should precede stronger ones. Its theoretical results
indicate that the benefit of one order grows with the performance gap between the two orders. We do not compete on
the ordering question; we fix one order (quantize, then sparsify) and measure what each stage delivers in a real
serving stack.

**Quantization and integer-only inference.** The integer-arithmetic-only formulation of [6] is the basis of most
deployment toolchains, and post-training quantizers that avoid retraining are now standard [11]. Accuracy-oriented
variants redistribute precision across layers [7, 9] or adapt bit-width to the device [10]. All of them assume the
quantized graph is what gets executed; our result is a case where that assumption fails before accuracy enters the
picture.

**Quantization of transformers.** ViT quantization is an active field, and it would be wrong to read our negative
result as "transformers cannot be quantized". PTQ4ViT [7] handles the uneven activation distributions of attention
blocks, and H-ViT [8] shows that symmetric, layer-wise quantization with power-of-two scaling can approach the
floating-point-scaling counterpart, precisely because earlier ViT schemes retained floating-point scale factors. Our
finding is narrower and complementary: with an off-the-shelf TensorRT pipeline and no transformer-specific
treatment, the engine may end up containing no quantized weights at all.

**Portability of quantized inference.** [3] holds the ONNX artifact and quantization scales fixed across seven
hardware classes and reports three failures: the sign of the INT8 speedup follows the CPU dot-product ISA, INT8
outputs are not portable across differing integer kernels, and vendor NPUs own quantization, with a bring-your-own
QDQ graph failing silently on one of them. Our ViT case adds a failure their control set does not cover: a
GPU-class runtime on a supported ISA, with scales present, where no weights end up quantized.

**Architectures and lightweight backbones.** We use ResNet-18 and ResNet-50 [12]; the compact transformer follows
the formulation of [13], and the standard models used for the engine audit are DeiT-style and Swin-Ti [14] from
`timm`. Efficient-backbone design [15] and the broader transformer literature [5] motivate the accuracy range we
target, but our models are deliberately small: the question is what the serving stack does, not which backbone is
strongest.

**Medical image classification and edge benchmarking.** Deep learning is well established in medical imaging [16],
and MedMNIST v2 [2] provides the standardised 28×28 subsets and reference baselines we use. On the device side, [4]
compares neural-network performance on the Orin Nano. Our study differs in being multi-dataset and
medical-image-specific, in auditing each rung of the precision ladder rather than comparing frameworks, and in
reporting board-level energy and a ten-minute thermal soak.

"""

s = s[:start] + NEW + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

import re
cited = sorted({int(x) for x in re.findall(r"\[(\d+)(?:,\s*\d+)*\]", s)} |
               {int(y) for grp in re.findall(r"\[(\d+(?:,\s*\d+)+)\]", s) for y in re.findall(r"\d+", grp)})
print("cited numbers:", cited)
print("listed:", list(range(1, 18)))
print("uncited:", [i for i in range(1, 18) if i not in cited])
