"""Move the real-time latency table to Online Resource 1 and summarise it in one sentence."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

start = s.find("**Table 7. Latency distribution and deadline-miss rate on the RTX 4090 D")
assert start > 0, "table 4 not found"
end = s.find("Three observations matter for a real-time reading.")
assert end > start
table_md = s[start:end].rstrip() + "\n"

summary = """The full distribution is given in Online Resource 1 (Table S3); what it shows is that on the workstation the
slowest configuration (ResNet-18 FP32) has a p99 of 0.44 ms against the 33.3 ms budget, so **no configuration misses
either deadline**, and that the tail is short: the p99 never exceeds 1.08x the median.

"""
s = s[:start] + summary + s[end:]

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

# append to the supplementary file
SUP = r"D:\Harness\pqqp-overlap\docs\paper\ESM_1.md"
t = io.open(SUP, encoding="utf-8").read()
t = t.rstrip() + "\n\n" + table_md.replace("**Table 7.", "**Table S3.")
io.open(SUP, "w", encoding="utf-8", newline="\n").write(t)
print("moved real-time table to ESM_1 as Table S3")
