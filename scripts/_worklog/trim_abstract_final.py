"""Rewrite the abstract to fit 150-250 words while keeping every corrected statement."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

NEW = """Deploying a medical image classifier to an edge device usually means compressing it: FP16, then INT8, then perhaps
structured sparsity, under the assumption that each step buys speed at a small, predictable accuracy cost. We audit
that assumption end to end for nine MedMNIST v2 datasets, three architectures (two ResNets and a compact vision
transformer, ViT) and four serving paths built with TensorRT, on an RTX 4090 D workstation, a Jetson Orin Nano Super
and an RTX 4060 Laptop GPU.

FP16 is the reliable gain: 2.94x (95% confidence interval [2.91, 2.98]) for ResNet-18, 2.57x [2.54, 2.61] for
ResNet-50 and 1.39x [1.29, 1.50] for the ViT, over 27 runs per architecture. INT8 is not a guaranteed second step.
For the CNNs the implicit calibration path quantizes (engine-size ratio 0.16 and 0.21) and yields 4.06x and 2.94x;
for every vision transformer we built it returns an all-FP32 engine of unchanged size, with no INT8 tensors. Two
controls narrow this down: an entropy calibrator changes nothing (ratio 0.999), while the same network under an
explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors (engine 0.38x). No accuracy comparison survived
Benjamini-Hochberg correction, and 17 of 18 cells lie within one percentage point under a two one-sided test (TOST).

On the edge, FP16 gives 1.60x with 58% lower energy for ResNet-18, preprocessing being only 3-5% of end-to-end
latency. No measured configuration misses a 30 FPS deadline, so on these devices the binding budget is energy and
thermal headroom rather than frame time. Report the engine-size ratio before any INT8 speedup; if it is near one,
use explicit Q/DQ."""

m = re.search(r"## Abstract\s*(.*?)\*\*Keywords\*\*", s, re.S)
assert m, "abstract not found"
s = s[:m.start(1)] + NEW + "\n\n" + s[m.end(1):]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

ab = re.search(r"## Abstract\s*(.*?)\*\*Keywords\*\*", s, re.S).group(1)
print("abstract words:", len(ab.split()))
