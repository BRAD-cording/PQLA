"""Place the supplement pointer after the C3 sentence without disturbing its binding."""
import io
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

bad = " The full table, with every cell's p and q, is Online Resource 1, Table S5.."
if bad in s:
    s = s.replace(bad, ".", 1)
    print("removed duplicated sentence and period")

target = "the only cells below 0.05 before correction)."
if target in s:
    s = s.replace(target, target + " The full table, with every cell's p and q, is Online Resource 1, Table S5.", 1)
    print("pointer appended after the sentence")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
i = s.find("BH-FDR")
print(s[i:i + 340])
