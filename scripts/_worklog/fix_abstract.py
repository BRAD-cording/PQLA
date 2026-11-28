"""Rewrite abstract to <=250 words and keywords to 6, per JRTIP requirements."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

NEW_ABS = """Deploying a medical image classifier to an edge device usually means compressing it: FP16, then INT8, then perhaps
structured sparsity, under the assumption that each step buys speed at a small, predictable accuracy cost. We audit
that assumption end-to-end for nine MedMNIST v2 datasets, three architectures (two ResNets and a compact vision
transformer), and four serving paths built with TensorRT, on an RTX 4090 workstation, a Jetson Orin Nano Super, and an
RTX 4060 Laptop GPU.

*FP16 is the reliable gain*: 2.94x (95% CI [2.91, 2.98]) for ResNet-18, 2.57x [2.54, 2.61] for ResNet-50 and 1.39x
[1.29, 1.50] for the ViT, over 27 runs per architecture. *INT8 is not a guaranteed second step*: for the CNNs it
quantizes (engine-size ratio 0.16 and 0.21) and yields 4.06x and 2.94x, but for every vision transformer we built it
does not quantize at all - engine size is unchanged across eight topologies and three standard timm models,
layer-by-layer inspection finds no INT8 tensors, and the pattern reproduces on two TensorRT versions and three
devices. The 0.91x we first measured is therefore an artifact of the quantizer declining to act. *Accuracy*: no
comparison survived Benjamini-Hochberg correction, and 17 of 18 cells are equivalent within one percentage point
under TOST.

On the edge, FP16 gives 1.60x with 58% lower energy for ResNet-18, with preprocessing only 3-5% of end-to-end
latency. We recommend reporting the engine-size ratio alongside any INT8 speedup.

**Keywords**: edge deployment; TensorRT; post-training quantization; INT8; medical image classification; deployment
audit"""

start = s.find("## Abstract")
end = s.find("\n---", start)
old = s[start:end]
s = s[:start] + "## Abstract\n\n" + NEW_ABS + "\n" + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

m = re.search(r"## Abstract\s*(.*?)\*\*Keywords\*\*", s, re.S)
body = m.group(1)
words = len(re.findall(r"[A-Za-z][A-Za-z0-9'-]*", body))
print(f"new abstract words: {words}")
print("keywords:", len([k for k in NEW_ABS.split('**Keywords**:')[1].split(';') if k.strip()]))
