"""最终检查：台账中是否还有 OPEN/FIXING 的异议行。"""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

pat = re.compile(r"^\| (R\d\.\d|N\d+) ")
open_rows, fixed, limit = [], 0, 0
for l in L:
    if not pat.match(l):
        continue
    if "`OPEN`" in l or "`FIXING`" in l:
        open_rows.append(l)
    elif "`FIXED`" in l:
        fixed += 1
    elif "`LIMIT`" in l:
        limit += 1

print(f"FIXED={fixed}  LIMIT={limit}  OPEN/FIXING={len(open_rows)}")
for r in open_rows:
    print("  !!", r[:120])
