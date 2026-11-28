"""Trim the real-time section back under the 12-page limit (fold the small slack table into prose)."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

start = s.find("**Table 5. Budget slack at the two deployment targets.**")
end = s.find("The practical consequence is a re-ordering of effort")
assert start > 0 and end > start, "table 5 block not found"

replacement = """On the edge device the end-to-end p95 is 1.96 ms for ResNet-18 FP16 and 3.01 ms for FP32, against the same
33.3 ms budget: at most 5% of frames can exceed it and the margin exceeds an order of magnitude. What limits a
sustained edge deployment is therefore not per-frame latency but two other quantities we report: energy per
inference (Sect. 4.6) and the thermal steady state, where a 600 s soak drives the module to 61% of its nominal clock.
A 39% clock reduction is invisible in a cold-start median and is what a real-time budget must absorb.

"""
s = s[:start] + replacement + s[end:]

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("table 5 folded into prose")
