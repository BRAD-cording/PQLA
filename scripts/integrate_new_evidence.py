"""整合四项新证据：拓扑矩阵、TRT 10.3 复现、TOST、峰值内存。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()


def sub(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        print(f"OK   {tag}")
    else:
        print(f"MISS {tag}")


# ---- 1) 摘要：拓扑矩阵口径 ----
sub("for the single compact ViT topology we trained it **does not quantize at all** \u2014 the engine size is\n"
    "unchanged in every dataset and batch-size cell we checked, and a layer-by-layer inspection finds **no INT8\n"
    "tensors in the engine**.",
    "for **every ViT variant we built** (eight topologies spanning patch size, depth, width and pooling) it\n"
    "**does not quantize at all** \u2014 engine size is unchanged in every dataset and batch-size cell, a layer-by-layer\n"
    "inspection finds **no INT8 tensors**, and the pattern reproduces on a second TensorRT version.",
    "abstract: topology matrix")

# ---- 2) §4.2 机制段后追加拓扑矩阵 + TRT 10.3 ----
anchor = "**Why the mean is misleading.**"
ADD = """**Is this specific to one topology?** No. We exported eight ViT variants that differ in patch size {2, 4, 7},
depth {4, 6, 12}, width {128, 192, 384} and pooling {mean, CLS}, and built FP32 and INT8 engines for each. All eight
behave identically: the engine-size ratio stays between 0.995 and 1.003, i.e. **none of them quantizes** (Table 2b).
For contrast, the two ResNets quantize to 0.16 and 0.21 on the same machine.

**Table 2b. ViT topology sweep (engine-size ratio INT8/FP32; weights need not be trained for a size audit).**

| Variant | Patch | Depth | Width | Pooling | Ratio | INT8 applied |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| base | 4 | 6 | 192 | mean | 0.996 | no |
| d4 | 4 | 4 | 192 | mean | 0.996 | no |
| d12 | 4 | 12 | 192 | mean | 1.002 | no |
| w128 | 4 | 6 | 128 | mean | 1.003 | no |
| w384 | 4 | 6 | 384 | mean | 1.003 | no |
| CLS | 4 | 6 | 192 | CLS | 1.002 | no |
| p7 | 7 | 6 | 192 | mean | 0.996 | no |
| p2 | 2 | 6 | 192 | mean | 0.995 | no |

**Is this specific to one runtime version?** No. Rebuilding the same two models on the same RTX 4090 with
TensorRT 10.3.0 (instead of 10.16.1.11) reproduces the split: the ViT ratio is 1.016 and the ResNet-18 ratio is 0.181.
The non-application therefore follows the model graph, not the runtime version and not the device.

"""
sub(anchor, ADD + anchor, "§4.2 topology + TRT10.3")

# ---- 3) §4.3 TOST ----
old_tost = ("A formal\n"
            "equivalence test (TOST) at a pre-specified margin is the appropriate analysis for an equivalence claim and is\n"
            "not performed here.")
new_tost = ("We therefore ran two one-sided equivalence tests (TOST) with a\n"
            "pre-specified margin of one percentage point: **17 of 18 cells are equivalent within 1 pp at "
            "alpha = 0.05**. The exception is RetinaMNIST under INT8 (mean +0.21 pp, TOST p = 0.168), where the "
            "confidence interval is too wide for an equivalence claim at this margin.")
sub(old_tost, new_tost, "§4.3 TOST results")

# ---- 4) §4.6 峰值内存 ----
anchor_mem = "Note that this soak uses the separate 600 s protocol"
ADD_MEM = """**Peak resident memory.** Because the Orin shares 8 GB between CPU and GPU, memory is a first-class deployment
constraint. Sampling `tegrastats` RAM during inference gives a peak of **5.49 GB of the 8 GB shared pool** for
ResNet-18 (5487 MB FP32, 5492 MB FP16). This is total system residency captured at the board level, not a
per-process RSS, but it is the number a practitioner faces when deciding whether a second service can co-reside.

"""
sub(anchor_mem, ADD_MEM + anchor_mem, "§4.6 memory")

# ---- 5) §6 局限：更新"应复测标准 ViT" ----
sub("and the ViT's no-op finding should be re-tested on standard ViT\n   variants before being generalized.",
    "and although the no-op reproduces across eight ViT topologies and two TensorRT versions, all of them\n   remain our own compact architecture family rather than standard DeiT/Swin models.",
    "§6 limitation update")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("written")
