"""Integrate the Q/DQ measurement and the per-class medical evidence, and correct the recommendation."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
log = []


def rep(old, new, tag):
    global s
    assert old in s, f"MISS: {tag}"
    s = s.replace(old, new, 1)
    log.append(f"OK   {tag}")


# ---------- 1. §4.2: what the Q/DQ engine actually does ----------
rep("""Swapping the calibrator from MinMax to Entropy changes nothing (ratio 0.999), so calibration quality is not the
cause. Converting the network to an explicit symmetric INT8 Q/DQ graph does: the engine is **0.379x** the FP32
engine and holds **206 `int8` tensors against 84 `float32`**. The ViT quantizes.""",
    """Swapping the calibrator from MinMax to Entropy changes nothing (ratio 0.999), so calibration quality is not the
cause. Converting the network to an explicit symmetric INT8 Q/DQ graph does change the artifact: the engine is
**0.378x** the FP32 engine and holds **206 `int8` tensors against 84 `float32`**. The ViT quantizes.

**Quantized is not the same as faster.** We then measured that engine. On 800 test images it reproduces the FP32
decisions in 98.75% of cases and its accuracy is unchanged within noise (93.75% against 93.12%; largest logit
deviation 2.86), so the quantized weights are usable. Its latency, however, is **0.303 ms p50 against 0.207 ms for
FP32 - a factor 0.68, i.e. 32% slower** - with a coefficient of variation of 23% against 2.8%. A weight-quantized
engine that keeps most tensors in floating point pays reformatting costs without collecting the tensor-core gain.
Two consequences follow, and they matter more than the size ratio itself: an engine-size ratio near 0.38 certifies
that the weights were quantized, not that INT8 arithmetic is executing; and the remedy for a no-op is not
"convert to Q/DQ and ship", but "convert, then measure the latency".""",
    "4.2 Q/DQ measured")

# ---------- 2. abstract: recommendation ----------
rep("explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors (engine 0.38×).",
    "explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors (engine 0.38x) - yet that engine runs 32% slower "
    "than FP32, so a small engine does not imply INT8 arithmetic.",
    "abstract QDQ finding")

rep("Report the engine-size ratio before any INT8 speedup; if it is near one,\nuse explicit Q/DQ.",
    "Report the engine-size ratio before any INT8 speedup, and measure the latency even when the engine does shrink.",
    "abstract recommendation")

# ---------- 3. §5 decision procedure ----------
rep("""3. **If the ratio is near one, rebuild through explicit Q/DQ.** On the same GPU, runtime and ISA, the implicit
   route left one transformer in FP32 while the explicit route quantized it; do not conclude that the architecture
   cannot be quantized.""",
    """3. **If the ratio is near one, do not conclude that the architecture cannot be quantized - but do not assume
   Q/DQ is the cure either.** On the same GPU, runtime and ISA, the implicit route left one transformer in FP32 while
   an explicit Q/DQ graph quantized it; that engine was nevertheless 32% slower than FP32. Convert, then measure.""",
    "5 decision procedure")

# ---------- 4. conclusion ----------
rep("""so the silent no-op belongs to the implicit calibration path, not to transformers. The
transferable artifacts are therefore two: report `size(INT8)/size(FP32)` before reporting an INT8 speedup, and when
it comes back near one, build the network through explicit Q/DQ instead of trusting the flag.""",
    """so this no-op belongs to the implicit calibration path, not to transformers. The transferable artifacts are
therefore two: report `size(INT8)/size(FP32)` before reporting an INT8 speedup, and treat the ratio as a screen only -
our own Q/DQ engine shrank to 0.38x and still ran 32% slower than FP32, so the latency must be measured even when the
engine does shrink.""",
    "7 conclusion")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\n".join(log))
