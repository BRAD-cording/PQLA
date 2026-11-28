"""Make pandoc's longtable output compatible with two-column LaTeX.

longtable cannot be used in twocolumn mode. Wide tables are converted to
table* (spanning both columns) with a plain tabular body.
"""
import re
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "paper.tex"
DST = sys.argv[2] if len(sys.argv) > 2 else "paper_2col.tex"

with open(SRC, encoding="utf-8") as fh:
    tex = fh.read()


def convert_block(m):
    head = m.group(1)      # colspec after longtable[]
    body = m.group(2)
    # caption (may contain \\tabularnewline)
    cap = ""
    mcap = re.search(r"\\caption\{(.*?)\}\s*(?:\\tabularnewline)?", body, re.S)
    if mcap:
        cap = mcap.group(1).strip()
        body = body[:mcap.start()] + body[mcap.end():]
    # drop longtable-only footers
    for token in ("\\endfirsthead", "\\endhead", "\\endfoot", "\\endlastfoot"):
        body = body.replace(token, "")
    body = body.replace("\\tabularnewline", "")
    cap_tex = f"\\caption{{{cap}}}\n" if cap else ""
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n"
            + cap_tex
            + f"\\begin{{tabular}}{{{head.strip()}}}\n{body.strip()}\n\\end{{tabular}}\n"
            + "\\end{table*}\n")


pattern = re.compile(r"\\begin\{longtable\}\[\]\{(.*?)\}(.*?)\\end\{longtable\}",
                     re.S)
out, n = pattern.subn(convert_block, tex)
print(f"converted {n} longtable blocks")

# two-column needs the multicol-safe graphics and a couple of packages
if "\\usepackage{booktabs}" not in out:
    out = out.replace("\\usepackage{graphicx}",
                      "\\usepackage{graphicx}\n\\usepackage{booktabs}\n"
                      "\\usepackage{array}\n\\usepackage{float}")
with open(DST, "w", encoding="utf-8") as fh:
    fh.write(out)
print("wrote", DST)
