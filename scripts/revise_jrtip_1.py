"""JRTIP 版修订（第 1 轮）：回应专家 fatal/major。

修订项：
 R1 标题去 "Architecture-Aware" 过度宣称，foreground real-time
 R2 摘要：ViT no-op 改为"单一拓扑 + 逐层证据"，删"非架构属性"的因果断言
 R3 §3.3 重复句修复
 R4 §4.2 机制段：改为逐层证据（0 个 int8 张量）+ 中位数 0.994 分布
 R5 表 3：INT8 n 改 6（排除 ViT），OCT −0.30pp
 R6 §4.3：0.20 → 0.30 pp，说明 n 差异与 TOST 边界
 R7 §5：删 "survives all of their controls"
 R8 §3.5：补 FP16 体积比 0.60 作为第二个正例
"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()


def sub(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        print(f"OK   {tag}")
    else:
        print(f"MISS {tag}")


# ---------- R1 标题 ----------
sub("# When Does Compression Pay Off? An Architecture- and Runtime-Aware Audit of TensorRT Serving "
    "for Lightweight\nMedical Image Classifiers",
    "# When Does Compression Pay Off? A Real-Time Serving Audit of Precision Ladders for Lightweight "
    "Medical Image\nClassifiers on a GPU and an Edge SoC",
    "R1 title")

# ---------- R2 摘要 ----------
sub("2.94×; for our ViT it **does not quantize at all** — the engine size is unchanged (ratio 1.00 in 9 of 9\n"
    "dataset–architecture checks, and at batch 1/8/32) and outputs differ by 0 to 1.3e-3. The 0.91× \"INT8 speedup\" we\n"
    "initially measured is therefore an artifact of the quantizer silently declining to act, not a property of the\n"
    "architecture.",
    "2.94×; for the single compact ViT topology we trained it **does not quantize at all** — the engine size is\n"
    "unchanged in every dataset and batch-size cell we checked, and a layer-by-layer inspection finds **no INT8\n"
    "tensors in the engine**. The 0.91× \"INT8 speedup\" we initially measured is therefore an artifact of the\n"
    "quantizer declining to act for this model; we cannot attribute it to the architecture family.",
    "R2 abstract ViT scope")

# ---------- R3 §3.3 重复句 ----------
sub("No early stopping or hyper-parameter search was used: accuracies serve relative comparison only. We claim no competitive\n"
    "accuracy; our mean difference to the published MedMNIST baselines is -0.75 pp (n = 18). Against the published MedMNIST R\n"
    "average (absolute mean 1.23 pp, n = 18); the exception is RetinaMNIST (−5.0 to −6.5 pp), whose training split has\n"
    "only 1080 images.",
    "No early stopping or hyper-parameter search was used: accuracies serve relative comparison only, and we claim no\n"
    "competitive accuracy. Against the published MedMNIST ResNet-18/50 baselines (28×28), our accuracies differ by\n"
    "−0.75 pp on average (absolute mean 1.23 pp, n = 18); the exception is RetinaMNIST (−5.0 to −6.5 pp), whose\n"
    "training split has only 1080 images.",
    "R3 duplicate sentence")

# ---------- R4 §4.2 机制段 ----------
old_mech = s[s.find("**Mechanism, stated narrowly.**"):]
old_mech = old_mech[:old_mech.find("\n\n")]
new_mech = """**Mechanism: what the engine actually contains.** To move beyond inference from file size, we serialised the ViT
INT8 engine and the ResNet-18 INT8 engine and inspected them layer by layer with Polygraphy. The contrast is
categorical: the ResNet-18 engine contains 21 INT8 convolution layers (`CaskConvolution`) and 54 tensors declared
`int8`; the ViT engine contains **zero `int8` tensors** and 194 `float32` tensors, i.e. every layer runs in FP32.
TensorRT logs a missing dynamic range on a positional-embedding broadcast tensor in the first build; after
retraining that tensor receives a scale and the engine is *still* FP32-only, so the missing scale is not the whole
story. The defensible claim is the observable one: **for this ViT topology, TensorRT elects non-integer tactics and
the resulting engine quantizes no weights**. We do not claim to know TensorRT's internal heuristic.

**Why the mean is misleading, and what the distribution shows.** Across the 27 ViT configurations the INT8/FP32
latency ratio has median **0.994**, with 18 of 27 runs inside [0.98, 1.06] — the signature of two engines computing
the same thing. The mean of 0.91 is dragged down by a minority of builds in which the INT8-flagged engine measured
2.6× *slower* (worst case 0.38), consistent with worse tactic selection or thermal contention in those runs rather
than with any quantized computation. Reporting only the mean would misrepresent both directions."""
sub(old_mech, new_mech, "R4 mechanism + distribution")

# ---------- R5 表 3 ----------
start = s.find("| Dataset | Precision | n | Mean Δacc |")
end = s.find("\n\n", s.find("| *(6 further datasets)*", start))
old_tbl = s[start:end if end > 0 else len(s)]
new_tbl = """| Dataset | Precision | n | Mean Δacc | 95% CI | p | q (BH) | Verdict |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| PathMNIST | FP16 | 9 | +0.0000 | [−0.0001, +0.0002] | 0.665 | 0.949 | n.s. |
| PathMNIST | INT8 | 6 | −0.0016 | [−0.0062, +0.0030] | 0.418 | 0.835 | n.s. |
| OCTMNIST | FP16 | 9 | +0.0000 | [−0.0004, +0.0004] | 1.000 | 1.000 | n.s. |
| OCTMNIST | INT8 | 6 | **−0.0030** | [−0.0081, +0.0021] | 0.188 | 0.835 | n.s. |
| BloodMNIST | FP16 | 9 | +0.0000 | [−0.0002, +0.0002] | 0.729 | 0.949 | n.s. |
| BloodMNIST | INT8 | 6 | +0.0007 | [−0.0005, +0.0019] | 0.181 | 0.835 | n.s. |
| *(6 further datasets)* | FP16 / INT8 | 9 / 6 | \\|Δ\\| ≤ 0.0011 | — | — | ≥ 0.835 | n.s. |"""
sub(old_tbl, new_tbl, "R5 Table 3")

# ---------- R6 §4.3 文本 ----------
sub("**BH-FDR: 0 of 18 comparisons survived correction.** The largest absolute change is 0.20 pp (OCTMNIST INT8, p = 0.18). We state this\n"
    "carefully: **we did not detect an accuracy difference**, which is not the same as demonstrating equivalence — with\n"
    "9 runs per cell we can bound the typical effect to a few tenths of a point, not to zero.",
    "**BH-FDR: 0 of 18 comparisons survived correction** (smallest q = 0.835). The largest absolute change is\n"
    "**0.30 pp** (OCTMNIST INT8). Note the differing cell sizes: FP16 cells aggregate nine runs (three architectures),\n"
    "whereas INT8 cells aggregate six, because the ViT's INT8 pairings are excluded — its engine is not quantized, so\n"
    "they carry no information about INT8 accuracy. We state the result carefully: **we did not detect an accuracy\n"
    "difference**, which is not the same as demonstrating equivalence. With six to nine paired runs per cell we can\n"
    "bound the typical effect to a few tenths of a point for most datasets, but not to zero, and not for\n"
    "BreastMNIST or RetinaMNIST, whose confidence intervals span more than one percentage point. A formal\n"
    "equivalence test (TOST) at a pre-specified margin is the appropriate analysis for an equivalence claim and is\n"
    "not performed here.",
    "R6 accuracy text")

# ---------- R7 §5 ----------
sub("Our ViT case adds a failure that survives all of their controls:\n"
    "same device, same runtime, same ISA, scales present — and no quantization.",
    "Our ViT case adds a failure that their control set does not cover: a GPU-class runtime on a supported ISA, with\n"
    "scales present, where no weights end up quantized.",
    "R7 control-set wording")

# ---------- R8 §3.5 第二个正例 ----------
sub("Check 3 is insufficient in both directions, which is why we lead with check 1: in our initial ViT build the log named\n"
    "a missing dynamic range on a positional-embedding broadcast, but in the retrained model the same broadcast tensor\n"
    "*does* receive a scale and the engine is *still* FP32-sized.",
    "Check 3 is insufficient in both directions, which is why we lead with check 1: in our initial ViT build the log named\n"
    "a missing dynamic range on a positional-embedding broadcast, but in the retrained model the same broadcast tensor\n"
    "*does* receive a scale and the engine is *still* FP32-sized.\n\n"
    "The same ratio also works as a positive control in the other direction: for the ViT, FP16 shrinks the engine to\n"
    "6.68 MB from 11.18 MB (ratio 0.60) while INT8 leaves it at 1.00 — so the check separates a precision mode that\n"
    "did take effect from one that did not, on the same model.",
    "R8 FP16 positive control")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\nwritten")
