"""Rewrite the manuscript around the corrected finding:
the implicit INT8 path silently no-ops; explicit Q/DQ quantizes the ViT.
"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
log = []


def rep(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        log.append(f"OK   {tag}")
    else:
        log.append(f"MISS {tag}")


# ---------- title ----------
rep("# When Does Compression Pay Off? A TensorRT Audit of Precision Ladders for Lightweight Medical Image Classifiers",
    "# When Does Compression Pay Off? A TensorRT Audit of Implicit and Explicit INT8 Paths for Lightweight Medical "
    "Image Classifiers",
    "title")

# ---------- abstract ----------
m = re.search(r"## Abstract\s*(.*?)\n---", s, re.S)
if m:
    old_abs = m.group(1)
    kw = re.search(r"\*\*Keywords\*\*:(.*)$", old_abs, re.S)
    new_abs = """Deploying a medical image classifier to an edge device usually means compressing it: FP16, then INT8, then
perhaps structured sparsity, under the assumption that each step buys speed at a small, predictable accuracy cost. We
audit that assumption end-to-end for nine MedMNIST v2 datasets, three architectures (two ResNets and a compact vision
transformer), and four serving paths built with TensorRT, on an RTX 4090 D workstation, a Jetson Orin Nano Super, and
an RTX 4060 Laptop GPU.

*FP16 is the reliable gain*: 2.94x (95% CI [2.91, 2.98]) for ResNet-18, 2.57x [2.54, 2.61] for ResNet-50 and 1.39x
[1.29, 1.50] for the ViT, over 27 runs per architecture. *INT8 is not a guaranteed second step, and the failure is
locatable*: for the CNNs the implicit calibration path quantizes (engine-size ratio 0.16 and 0.21) and yields 4.06x
and 2.94x, but for every vision transformer we built it silently returns an FP32 engine - size unchanged, zero INT8
tensors. Two controls place the fault in that path rather than in the architecture: an entropy calibrator changes
nothing (ratio 0.999), while the same network under an explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors
(engine 0.38x). *Accuracy*: no comparison survived Benjamini-Hochberg correction, and 17 of 18 cells lie within one
percentage point under TOST.

On the edge, FP16 gives 1.60x with 58% lower energy for ResNet-18, with preprocessing only 3-5% of end-to-end
latency. Report the engine-size ratio before any INT8 speedup; if it is near one, use explicit Q/DQ.

**Keywords**:""" + (kw.group(1) if kw else "")
    s = s[:m.start()] + "## Abstract\n\n" + new_abs + "\n\n---" + s[m.end():]
    log.append("OK   abstract")

# ---------- contribution 2 ----------
rep("""2. **A negative result with a mechanism, and a check that costs nothing.** INT8 does not quantize any of the eleven
   vision transformers we built: engine size is unchanged, a layer-by-layer inspection finds no INT8 tensors, and the
   behaviour reproduces across devices and runtime versions, while the same pipeline quantizes both ResNets. We
   propose the engine-size ratio as a necessary precondition for interpreting any INT8 latency number.""",
    """2. **Where the INT8 failure lives, and a check that costs nothing.** The implicit calibration path silently returns
   FP32 engines for every transformer we built (size unchanged, zero INT8 tensors), while an explicit symmetric Q/DQ
   graph quantizes the same ViT to 206 INT8 tensors at 0.38x and an entropy calibrator changes nothing. The failure is
   therefore in the implicit path, not in the architecture. The engine-size ratio flags it in one comparison.""",
    "contribution 2")

# ---------- 4.2 heading ----------
rep("### 4.2 INT8 does not quantize the ViT",
    "### 4.2 The implicit INT8 path silently leaves the ViT in FP32",
    "4.2 heading")

# ---------- mechanism paragraph -> control battery ----------
rep("""The defensible claim is the observable one: **for this ViT topology, TensorRT elects non-integer tactics and
the resulting engine quantizes no weights**. We do not claim to know TensorRT's internal heuristic.""",
    """The observable claim is therefore precise: **the implicit calibration path produces an engine with no quantized
weights for this ViT topology**. What that leaves open is whether the architecture is the obstacle or the path is.

**Two controls settle that question.** We rebuilt the same ViT twice more (Table 2d). First, swapping the calibrator
from MinMax to Entropy changes nothing: the engine-size ratio is 0.999, so calibration quality is not the cause.
Second, we converted the network to an explicit symmetric INT8 Q/DQ graph (ONNX Runtime `QInt8` activations and
weights, `quant_pre_process`, float dequantisers kept on the biases, every zero-point int8) and built it with the
same TensorRT flags. That engine is **0.379x** the FP32 engine and contains **206 `int8` tensors and 84 `float32`**:
the ViT quantizes.

The reading is therefore neither "transformers cannot be quantized" nor "TensorRT refuses this graph", but: **the
implicit calibration path can return an all-FP32 engine without raising an error**, and the engine-size check is
what makes that visible. Practitioners who request `BuilderFlag.INT8` and read the latency without checking will
measure the FP32 graph.

**Table 2d. Control battery for the ViT (BloodMNIST, batch 1).** All builds use the same ONNX export and the same
TensorRT version; only the quantization path changes.

| Build | Path | Engine / FP32 | INT8 tensors | Quantized |
| --- | --- | ---: | ---: | --- |
| implicit, MinMax calibrator | `BuilderFlag.INT8` + calibrator | 1.000 | 0 | no |
| implicit, Entropy calibrator | `BuilderFlag.INT8` + calibrator | 0.999 | - | no |
| explicit Q/DQ, symmetric INT8 | ONNX Runtime QDQ + `BuilderFlag.INT8` | **0.379** | **206** | **yes** |
| ResNet-18, implicit, Entropy | `BuilderFlag.INT8` + calibrator | 0.159 | - | yes |
| ResNet-18, explicit Q/DQ | ONNX Runtime QDQ + `BuilderFlag.INT8` | parse rejected | - | not obtained |

The last row is an honest asymmetry rather than a result: the ResNet-18 Q/DQ graph was rejected by the TensorRT
parser at a convolution weight `DequantizeLinear` node, so the explicit-path evidence exists for the ViT only and
the CNN comparison rests on the implicit path.""",
    "mechanism -> control battery")

# ---------- limitations ----------
rep("""**Model family.** Two ResNets and a compact transformer family; we add three standard `timm` models for the engine
audit only, so the accuracy and latency results do not cover DeiT or Swin at full scale. No retrained 2:4 model was
produced, so the sparsity section is a cheap-path control rather than a verdict on sparsity.""",
    """**Asymmetry between the two controls.** The explicit Q/DQ evidence exists for the ViT only: the ResNet-18 Q/DQ
graph was rejected by the TensorRT parser at a convolution weight dequantiser, so the CNN side of the comparison
rests on the implicit path. The entropy-calibrator control is reported as an engine-size ratio without a
layer-by-layer dump.

**Model family.** Two ResNets and a compact transformer family; we add three standard `timm` models for the engine
audit only, so the accuracy and latency results do not cover DeiT or Swin at full scale. No retrained 2:4 model was
produced, so the sparsity section is a cheap-path control rather than a verdict on sparsity.""",
    "limitations")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\n".join(log))

body = re.search(r"## Abstract\s*(.*?)\*\*Keywords\*\*", s, re.S).group(1)
print("abstract words:", len(re.findall(r"[A-Za-z][A-Za-z0-9'-]*", body)))
