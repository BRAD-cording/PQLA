"""Move the sparsity table to Online Resource 1 and keep its conclusion in the text."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

m = re.search(r"\n\*\*Table 6\. .*?\n\n((?:\|.*\n)+)\n: \*\*Table 6\.\*\* [^\n]*\n", s, re.S)
if not m:
    m = re.search(r"\n: \*\*Table 6\.\*\*[^\n]*\n\n((?:\|.*\n)+)", s, re.S)

start = s.find(": **Table 6.**")
assert start > 0, "table 6 caption not found"
# the caption line and the table block above it
cap_end = s.find("\n", start) + 1
# find the table rows immediately before the caption
before = s[:start]
rows_start = before.rfind("\n\n|")
assert rows_start > 0
block = s[rows_start:cap_end]
s = s[:rows_start] + "\n" + s[cap_end:]
print("removed table 6 block, chars:", len(block))

# keep the numbers in prose if they are not already there
if "1.01-1.03" not in s and "1.01–1.03" not in s:
    s = s.replace("For the CNNs the sparse tactic is visible in the INFO log but buys 1–3%,",
                  "For the CNNs the sparse tactic is visible in the INFO log but buys 1–3% "
                  "(1.01–1.03x; Online Resource 1, Table S4),", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

# append to the ESM
SUP = r"D:\Harness\pqqp-overlap\docs\paper\ESM_1.md"
t = io.open(SUP, encoding="utf-8").read()
t = t.rstrip() + "\n\n" + block.replace("**Table 6.**", "**Table S4.**").strip() + "\n"
io.open(SUP, "w", encoding="utf-8", newline="\n").write(t)
print("appended to ESM as Table S4")
print("tables left in main text:", re.findall(r"\*\*Table (\d+)\.", s))
