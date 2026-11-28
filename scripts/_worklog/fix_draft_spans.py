"""修正草稿里两处代码片段（省略号）——用文件而非内联 PowerShell，避免反引号被吃掉。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

reps = [
    ("(`DequantizeLayer ... UINT8 zero_point`)",
     "(a `DequantizeLayer` node with a `UINT8` zero point)"),
    ("3. build-log lines such as `Missing scale and zero-point ...` \u2014 a hint, neither necessary nor sufficient.",
     "3. build-log lines such as `Missing scale and zero-point` \u2014 a hint, neither necessary nor sufficient."),
]

for a, b in reps:
    if a in s:
        s = s.replace(a, b)
        print("OK  ", a[:50])
    else:
        print("MISS", a[:50])

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
