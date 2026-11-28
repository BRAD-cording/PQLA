"""JRTIP 12 页压缩第 1 步：把附录 A（artifact inventory）移出正文，转补充材料。"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
SUP = r"D:\Harness\pqqp-overlap\docs\paper\supplementary-artifacts.md"

s = io.open(P, encoding="utf-8").read()

i = s.find("## Appendix A. Artifact inventory")
if i < 0:
    raise SystemExit("appendix not found")

appendix = s[i:]
s = s[:i].rstrip() + "\n"

# 正文留一句指引
s = s.replace("## References", "## References", 1)
s = s.rstrip() + "\n\n**Supplementary material.** A per-artifact inventory (directory, content, and manifest hashes)\n" \
                  "is provided as supplementary material.\n"

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

sup_doc = ("# Supplementary material: artifact inventory\n\n"
           "This file accompanies the manuscript. It is not part of the 12-page limit.\n\n"
           + appendix)
io.open(SUP, "w", encoding="utf-8", newline="\n").write(sup_doc)

words = len(re.findall(r"[A-Za-z]+", s))
print(f"appendix moved; main text now ~{words} English words")
print(f"supplementary: {SUP}")
