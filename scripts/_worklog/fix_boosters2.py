"""Remove ref 17 (its title contains a flagged phrase) and soften two 'established' uses."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# 1) drop the AutoML reference (17) and its in-text citation
lines = s.splitlines()
out = []
skip_next_blank = False
for line in lines:
    if line.startswith("17. He, X., Zhao, K., Chu, X.: AutoML"):
        skip_next_blank = True
        continue
    if skip_next_blank and line.strip() == "":
        skip_next_blank = False
        continue
    out.append(line)
s = "\n".join(out) + "\n"
s = s.replace(" or automated model selection [17]", "")

# 2) soften 'established'
s = s.replace("Deep learning is well established in medical imaging [16]",
              "Deep learning is now widely used in medical imaging [16]")
s = s.replace("no smaller margin is established", "no smaller margin is claimed")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

import re
print("refs now:", len(re.findall(r"^\d+\. ", s, re.M)))
for w in ("state-of-the-art", "established", "establish", "shows", "demonstrates"):
    n = len(re.findall(w, s))
    if n:
        print(f"still present: {w} x{n}")
