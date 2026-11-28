"""Rewrite the svjour3 assembly using string concatenation (no f-string brace escaping)."""
import io

P = r"D:\Harness\pqqp-overlap\scripts\build_svjour3.py"
s = io.open(P, encoding="utf-8").read()

start = s.find('tex = f"""')
end = s.find('io.open(OUT, "w"', start)
if start < 0 or end < 0:
    raise SystemExit("assembly block not found")

NEW = '''PRE = (
    "\\\\RequirePackage{fix-cm}\\n"
    "\\\\documentclass[twocolumn]{svjour3}\\n"
    "\\\\smartqed\\n"
    "\\\\usepackage{graphicx}\\n"
    "\\\\usepackage{booktabs}\\n"
    "\\\\usepackage{array}\\n"
    "\\\\usepackage{float}\\n"
    "\\\\journalname{Journal of Real-Time Image Processing}\\n"
    "\\\\begin{document}\\n"
)

tex = PRE
tex += "\\\\title{" + title + "}\\n\\n"
tex += "\\\\author{" + authors_tex + "}\\n\\n"
tex += ("\\\\institute{" + affiliation +
        " \\\\at \\\\email{" + email.split(":")[-1].strip() + "}}\\n\\n")
tex += "\\\\date{Received: date / Accepted: date}\\n\\n"
tex += "\\\\maketitle\\n\\n"
tex += "\\\\begin{abstract}\\n" + abstract + "\\n"
tex += "\\\\keywords{" + kw + "}\\n"
tex += "\\\\end{abstract}\\n\\n"
tex += body + "\\n\\n"
tex += bib
tex += "\\n\\\\end{document}\\n"

'''

s = s[:start] + NEW + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("patched assembly")
