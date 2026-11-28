"""用 600 s 新模型热数据替换 §4.6 的旧数字，并标明模型来源。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old_start = s.find("**Sustained load.**")
if old_start < 0:
    raise SystemExit("sustained paragraph not found")
old_end = s.find("\n\n", old_start)

NEW = """**Thermal soak.** Over a 600 s continuous run with the retrained model (the same model used in Table 4), FP32
sustains 886.5 inferences/s at a mean board power of 16.62 W (peak 17.57 W), with a mean temperature of 70.3 °C
(peak 74.3 °C) and the GPU frequency falling to 61% of nominal at its lowest; FP16 sustains 1031.3 inferences/s at
11.09 W (peak 11.28 W), 66.5 °C mean (peak 68.5 °C) and 57% minimum frequency. Both configurations remain stable
over the full ten minutes: the frequency reduction is mild and neither configuration approaches thermal shutdown.

Note that this soak uses the separate 600 s protocol described in §3.6 (2 Hz sampling), whereas the energy figures
in Table 4 come from the 30 s segment at 5 Hz; the two are reported separately rather than conflated."""

s = s[:old_start] + NEW + s[old_end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("§4.6 thermal paragraph replaced with 600 s retrained-model numbers")
