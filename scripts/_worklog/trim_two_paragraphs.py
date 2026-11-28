"""Trim the two paragraphs added in this round so the paper fits 12 pages."""
import io
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old_q = """**Quantized is not the same as faster.** We then measured that engine. On 800 test images it reproduces the FP32
decisions in 98.75% of cases and its accuracy is unchanged within noise (93.75% against 93.12%; largest logit
deviation 2.86), so the quantized weights are usable. Its latency, however, is **0.303 ms p50 against 0.207 ms for
FP32 - a factor 0.68, i.e. 32% slower** - with a coefficient of variation of 23% against 2.8%. A weight-quantized
engine that keeps most tensors in floating point pays reformatting costs without collecting the tensor-core gain.
Two consequences follow, and they matter more than the size ratio itself: an engine-size ratio near 0.38 certifies
that the weights were quantized, not that INT8 arithmetic is executing; and the remedy for a no-op is not
"convert to Q/DQ and ship", but "convert, then measure the latency"."""

new_q = """**Quantized is not the same as faster.** Measured on that engine: over 800 test images it reproduces the FP32
decisions in 98.75% of cases with accuracy unchanged within noise (93.75% against 93.12%), so the quantized weights
are usable; its latency, however, is **0.303 ms p50 against 0.207 ms for FP32 - 32% slower** - with a coefficient of
variation of 23% against 2.8%. A weight-quantized engine that keeps most tensors in floating point pays reformatting
costs without collecting the tensor-core gain. The size ratio near 0.38 therefore certifies that the weights were
quantized, not that INT8 arithmetic is executing, and the remedy for a no-op is "convert, then measure the latency"."""

old_j = """This journal's own record covers adjacent problems: energy-aware pruning and quantization for real-time
video [36], threading limits on an edge accelerator [37], NPU-GPU scheduling on mobile silicon [38], real-time
segmentation in histology [39], and GPU-based medical image propagation [40]."""

new_j = """This journal's record covers adjacent problems - energy-aware pruning and quantization [36], threading limits on
an edge accelerator [37], NPU-GPU scheduling [38], real-time histology segmentation [39] and GPU medical image
propagation [40]."""

saved = 0
for old, new, tag in ((old_q, new_q, "QDQ paragraph"), (old_j, new_j, "JRTIP cluster")):
    if old in s:
        saved += len(old.split()) - len(new.split())
        s = s.replace(old, new, 1)
        print("OK  ", tag)
    else:
        print("MISS", tag)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("words saved:", saved)
