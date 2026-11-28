"""逐行打印台账中每条异议的状态（用于校准统计）。"""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()
pat = re.compile(r"^\| (R\d\.\d|N\d+) ")

for l in L:
    m = pat.match(l)
    if not m:
        continue
    rid = m.group(1)
    if "`FIXED`" in l:
        st = "FIXED"
    elif "`LIMIT`" in l:
        st = "LIMIT"
    elif "`FIXING`" in l:
        st = "FIXING"
    elif "`OPEN`" in l:
        st = "OPEN"
    else:
        st = "??"
    print(f"{rid:6s} {st}")
