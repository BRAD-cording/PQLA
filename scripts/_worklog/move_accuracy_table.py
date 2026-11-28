"""Move Table 4 (accuracy / BH-FDR) to Online Resource 1 as Table S5."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

num = "4"
start = s.find(f": **Table {num}.**")
assert start > 0, "caption not found"
cap_end = s.find("\n", start) + 1
before = s[:start]
rows_start = before.rfind("\n\n|")
assert rows_start > 0, "rows not found"
block = s[rows_start:cap_end]
s = s[:rows_start] + "\n\n" + s[cap_end:]
print("moved block chars:", len(block))

# keep the essential numbers in prose
s = s.replace("**BH-FDR: 0 of 18 comparisons survived correction**",
              "**BH-FDR: 0 of 18 comparisons survived correction** (the full table, including every cell's p and q, is "
              "Online Resource 1, Table S5)", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

SUP = r"D:\Harness\pqqp-overlap\docs\paper\ESM_1.md"
t = io.open(SUP, encoding="utf-8").read()
t = t.rstrip() + "\n\n" + block.replace(f"**Table {num}.**", "**Table S5.**").strip() + "\n\n" + \
    "p: two-sided Welch t-test; q: Benjamini-Hochberg adjusted; n.s.: not significant at the 0.05 level after correction.\n"
io.open(SUP, "w", encoding="utf-8", newline="\n").write(t)

print("tables left in main text:", re.findall(r"\*\*Table (\d+)\.", s))
print("ESM tables:", re.findall(r"\*\*Table (S\d)\.", t))
