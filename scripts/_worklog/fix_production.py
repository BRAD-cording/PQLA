"""Repair the production defects introduced during renumbering/editing."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# 1) figure captions: all three were collapsed to "Figure 1."
n = [0]


def fix_caption(m):
    n[0] += 1
    return f"![Figure {n[0]}]({m.group(1)})\n\n**Figure {n[0]}."


s = re.sub(r"!\[Figure \d\]\(([^)]+)\)\s*\n+\*\*Figure \d\.", fix_caption, s)
print("figure captions renumbered:", n[0])

# 2) dropped initial W in section openers
s = s.replace("\ne describe the data", "\nWe describe the data")
s = s.replace("\n\ne describe the data", "\n\nWe describe the data")
s = s.replace("\ne report the ladder", "\nWe report the ladder")
s = s.replace("\n\ne report the ladder", "\n\nWe report the ladder")
s = re.sub(r"(^|\n)e describe the data", r"\1We describe the data", s)
s = re.sub(r"(^|\n)e report the ladder", r"\1We report the ladder", s)

# 3) duplicated sentence in the training paragraph
dup = ("No early stopping, hyper-parameter search was used: accuracies serve relative comparison only. ")
if dup in s:
    s = s.replace(dup, "", 1)
    print("duplicate sentence removed")

# 4) reconcile the largest-delta figure (artifact value is 0.30 pp)
s = s.replace("largest change 0.20 pp", "largest change 0.30 pp")
s = s.replace("largest change is 0.20 pp", "largest change is 0.30 pp")

# 5) name the actual SKU
s = s.replace("an RTX 4090 workstation", "an RTX 4090 D workstation")
s = s.replace("on the RTX 4090 (batch = 1)", "on the RTX 4090 D (batch = 1)")
s = s.replace("RTX 4090, a Jetson", "RTX 4090 D, a Jetson")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

# verify
for m in re.finditer(r"\*\*Figure (\d)\.", s):
    print("caption:", m.group(1))
print("stray 'e describe':", s.count("\ne describe"))
print("0.20 pp left:", s.count("0.20 pp"))
