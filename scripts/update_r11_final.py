"""把台账 R1.1 的归一化效应从中间值(n=33)更新为全量值(n=81)。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
s = io.open(P, encoding="utf-8").read()
old = "配对对照：修正后 Δacc **+2.67pp**（95%CI [+0.79,+4.56]，p=0.007，n=33）"
new = ("配对对照（全量 81 对）：修正后 Δacc **+1.16pp**（95%CI [+0.34,+1.98]，p=0.0064，n=81），"
       "单配置范围 −2.8pp ~ +17.5pp")
if old in s:
    s = s.replace(old, new)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("ledger R1.1 updated to n=81")
else:
    print("PATTERN NOT FOUND — 需人工核对")
