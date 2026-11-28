"""Repair the BH-FDR sentence after moving the accuracy table to the supplement."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

bad = " (the full table, including every cell's p and q, is Online Resource 1, Table S5)"
if bad in s:
    s = s.replace(bad, "", 1)
    print("removed inline pointer")

anchor = "the only cells below 0.05 before correction)"
i = s.find(anchor)
if i > 0 and "Online Resource 1, Table S5" not in s[i:i + 200]:
    j = i + len(anchor)
    s = s[:j] + " The full table, with every cell's p and q, is Online Resource 1, Table S5." + s[j:]
    print("appended separate sentence")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print(s[s.find("BH-FDR"):s.find("BH-FDR") + 330])
