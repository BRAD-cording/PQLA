"""Correct the statements the review panel showed to be false (tolerant, reports misses)."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
log = []


def sub(pattern, repl, tag, flags=re.S):
    global s
    new, n = re.subn(pattern, repl, s, count=1, flags=flags)
    if n:
        s = new
        log.append(f"OK   {tag}")
    else:
        log.append(f"MISS {tag}")


# C3 — tail bounds contradicted by Table S3 (max/p50 up to 1.67)
sub(r"the p99 never exceeds 1\.08x the median",
    "the p99 reaches at most 1.09x the median", "C3 p99 ratio (variant A)")
sub(r"p99 is at most 1\.08x the median and the\s+observed maximum at most 1\.14x",
    "the p99 reaches at most 1.09x the median and the slowest single inference observed anywhere was 0.46 ms on the "
    "workstation and 1.11 ms on the edge", "C3 tail bound (variant B)")

# M9 — 1.96 ms is the end-to-end mean; preprocessing is 0.089 ms
sub(r"Adding the end-to-end preprocessing of Sect\. 4\.6\s+\(([\d.]+) ms p95 for ResNet-18 FP16\) does not change that\.",
    r"Adding the full end-to-end pipeline of Sect. 4.6 (\1 ms p95 for ResNet-18 FP16) does not change that.",
    "M9 preprocessing mislabel")

# M8 — 224x224 was measured on the workstation only
sub(r"Neither device misses a 30 FPS deadline even at 224x224, so the budget that binds is energy and thermal headroom, not frame time\.",
    "No measured configuration misses a 30 FPS deadline, including the 224x224 workload on the workstation, so on these "
    "devices the budget that binds is energy and thermal headroom rather than frame time.",
    "M8 224x224 scope")

# M4 — §3.4 asserted a rejection that Table 3 refutes
sub(r"INT8 on the edge device is unavailable in this toolchain: both the MinMax and Entropy calibrators crash inside\s+"
    r"`calibrateEngine`, and an explicit ONNX QDQ graph is rejected \(a `DequantizeLayer` node with a `UINT8` zero point\) "
    r"on TRT 10\.3\s+\*and\* on TRT 10\.16 at the workstation\. Edge results are therefore FP32/FP16 only and do not enter "
    r"any INT8 claim\.",
    "INT8 on the edge device was not obtained with our pipeline: both the MinMax and the Entropy calibrator failed inside "
    "`calibrateEngine` without a retained diagnostic. Our first explicit Q/DQ export, whose zero-points were unsigned, was "
    "rejected at a `DequantizeLayer` node; after the zero-points were made signed and the bias dequantisers kept in "
    "floating point, the ViT Q/DQ graph builds on the workstation (Table 3). That corrected export was not ported to the "
    "edge device, so the edge results are FP32/FP16 only and do not enter any INT8 claim.",
    "M4 QDQ rejection scoped")

# M6 — "silently" conflicts with the paper's own log evidence
sub(r"without raising an error\*\*", "without failing the build**", "M6 silent wording")

# M1 — the conclusion retracted what the abstract claims
sub(r"which we report as an absence of detected difference rather than as\s+equivalence\.",
    "for which we report equivalence at the stated one-percentage-point margin in 17 of 18 cells and no detected "
    "difference in the eighteenth.", "M1 TOST in conclusion")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\n".join(log))
ab = re.search(r"## Abstract\s*(.*?)\*\*Keywords\*\*", s, re.S).group(1)
print("abstract words:", len(ab.split()))
