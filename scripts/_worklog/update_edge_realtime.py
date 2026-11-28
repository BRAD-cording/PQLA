"""Replace the edge p95 upper bound with the measured p99 from the Orin."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old = """On the edge device the end-to-end p95 is 1.96 ms for ResNet-18 FP16 and 3.01 ms for FP32, against the same
33.3 ms budget: at most 5% of frames can exceed it and the margin exceeds an order of magnitude. What limits a
sustained edge deployment is therefore not per-frame latency but two other quantities we report: energy per
inference (Sect. 4.6) and the thermal steady state, where a 600 s soak drives the module to 61% of its nominal clock.
A 39% clock reduction is invisible in a cold-start median and is what a real-time budget must absorb."""

new = """On the edge device we measured the same distribution (Jetson Orin Nano Super, MAXN_SUPER, trtexec timing, 2000
inferences, compute only). ResNet-18 runs at **p99 = 1.06 ms** in FP32 and **0.64 ms** in FP16; the ViT at 0.85 ms and
0.61 ms. Against the 33.3 ms budget that is a slack of 31x for the slowest configuration, so **at most 1% of frames
can miss a 30 FPS deadline** on the engine side, and adding the end-to-end preprocessing share measured in Sect. 4.6
(1.96 ms p95 for ResNet-18 FP16) does not change that conclusion.

What limits a sustained edge deployment is therefore not per-frame latency but two other quantities we report: energy
per inference (Sect. 4.6) and the thermal steady state, where a 600 s soak drives the module to 61% of its nominal
clock. A 39% clock reduction is invisible in a cold-start median and is what a real-time budget must absorb. INT8 is
not part of this picture because, as Sect. 3.4 records, the edge device could not build an INT8 engine at all: the
calibrator aborts with an illegal memory access on both the MinMax and the entropy path."""

assert old in s, "edge paragraph not found"
s = s.replace(old, new, 1)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("edge paragraph updated with measured p99")
