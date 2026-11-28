"""Tighten the two-column build to fit the 12-page limit."""
import re
import sys

SRC = sys.argv[1]
DST = sys.argv[2]

with open(SRC, encoding="utf-8") as fh:
    tex = fh.read()

PREAMBLE = r"""
\usepackage{caption}
\captionsetup{font=small,labelfont=bf,skip=3pt}
\setlength{\textfloatsep}{5pt plus 1pt minus 1pt}
\setlength{\floatsep}{5pt plus 1pt minus 1pt}
\setlength{\intextsep}{5pt plus 1pt minus 1pt}
\setlength{\abovecaptionskip}{3pt}
\setlength{\belowcaptionskip}{0pt}
\setlength{\parskip}{0pt}
\raggedbottom
"""

if "\\begin{document}" in tex and "textfloatsep" not in tex:
    tex = tex.replace("\\begin{document}", PREAMBLE + "\n\\begin{document}", 1)

# shrink figures to 82% of column width
n = 0


def shrink(m):
    global n
    n += 1
    return r"\includegraphics[width=0.82\columnwidth]{" + m.group(1) + "}"


tex = re.sub(r"\\includegraphics\{([^}]*)\}", shrink, tex)
# CJK-free glyph fixes for Latin Modern
tex = tex.replace("\u26a0\ufe0f", "Note:").replace("\u26a0", "Note:")
tex = tex.replace("\u2264", "$\\le$").replace("\u2265", "$\\ge$")
tex = tex.replace("\u2212", "$-$")
print("glyph fixes applied")
# split the over-wide verbatim formula line so it fits a column
tex = tex.replace("mu = mean(train), sd = std(train), x_norm = (x - mu) / (sd + 1e-6)",
                  "mu = mean(train), sd = std(train)\nx_norm = (x - mu) / (sd + 1e-6)")
print(f"shrunk {n} figures")

with open(DST, "w", encoding="utf-8") as fh:
    fh.write(tex)
print("wrote", DST)
