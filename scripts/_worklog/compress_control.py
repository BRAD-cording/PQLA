"""Compress the control-battery prose so the paper fits 12 pages with margin."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old_start = "The observable claim is therefore precise:"
old_end = "the CNN comparison rests on the implicit path."
i = s.find(old_start)
j = s.find(old_end)
assert i > 0 and j > i, "block not found"

new = """The observable claim is therefore precise: **the implicit calibration path produces an engine with no quantized
weights for this ViT topology**. Whether the obstacle is the architecture or the path is what the next two controls
decide (Table 2d).

Swapping the calibrator from MinMax to Entropy changes nothing (ratio 0.999), so calibration quality is not the
cause. Converting the network to an explicit symmetric INT8 Q/DQ graph does: the engine is **0.379x** the FP32
engine and holds **206 `int8` tensors against 84 `float32`**. The ViT quantizes. So the finding is neither
"transformers cannot be quantized" nor "TensorRT refuses this graph": **the implicit path can return an all-FP32
engine without raising an error**, and a request for `BuilderFlag.INT8` is not evidence that INT8 happened.

**Table 2d. Control battery, same ONNX export and TensorRT version; only the quantization path changes
(BloodMNIST, batch 1).**

| Build | Path | Engine / FP32 | INT8 tensors | Quantized |
| --- | --- | ---: | ---: | --- |
| implicit, MinMax | `BuilderFlag.INT8` + calibrator | 1.000 | 0 | no |
| implicit, Entropy | `BuilderFlag.INT8` + calibrator | 0.999 | - | no |
| explicit Q/DQ | ONNX Runtime QDQ + `BuilderFlag.INT8` | **0.379** | **206** | **yes** |
| ResNet-18, implicit, Entropy | `BuilderFlag.INT8` + calibrator | 0.159 | - | yes |
| ResNet-18, explicit Q/DQ | ONNX Runtime QDQ + `BuilderFlag.INT8` | parse rejected | - | not obtained |

The last row is an asymmetry, not a result: TensorRT rejected that graph at a convolution weight dequantiser, so the
explicit-path evidence exists for the ViT only and the CNN comparison rests on the implicit path."""

s = s[:i] + new + s[j + len(old_end):]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("control block compressed")
