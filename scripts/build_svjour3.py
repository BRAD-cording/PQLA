"""Build the JRTIP manuscript with Springer's official svjour3 class.

Folds in every fix discovered during bring-up:
  * pandoc macros (tightlist / pandocbounded / real) + calc
  * underscore escaping in the corresponding-author e-mail
  * longtable -> table* (twocolumn safe)
  * breakable \\texttt for long identifiers
  * Unicode -> LaTeX normalisation
"""
import io
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, "..", "docs", "paper"))
MD = os.path.join(PAPER, "01-draft.md")
OUT = os.path.join(PAPER, "paper_svjour3.tex")
PANDOC = os.path.join(os.environ.get("CONDA_PREFIX", "/home/ubuntu/miniforge3/envs/pqqp"),
                      "bin", "pandoc")

md = io.open(MD, encoding="utf-8").read()
lines = md.splitlines()


def md_to_tex(src):
    p = subprocess.run([PANDOC, "-f", "markdown", "-t", "latex", "--wrap=none"],
                       input=src.encode("utf-8"), stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if p.returncode != 0:
        print("[pandoc]", p.stderr.decode("utf-8")[:300])
    return p.stdout.decode("utf-8")


# ---------------- metadata ----------------
title_parts = [lines[0].lstrip("\ufeff").lstrip("#").strip()]
k = 1
while k < len(lines) and lines[k].strip() and not lines[k].startswith("**"):
    title_parts.append(lines[k].strip())
    k += 1
title = " ".join(title_parts)

authors_line = next((l for l in lines[:10] if l.startswith("**")), "")
affiliation = next((l for l in lines[:12] if "Universiti Utara" in l), "")
email_line = next((l for l in lines[:14] if "Corresponding author email" in l), "")
email = email_line.split(":", 1)[-1].strip().replace("_", "\\_")

m_abs = re.search(r"## Abstract\s*(.*?)\n---", md, re.S)
abstract_md = m_abs.group(1).strip() if m_abs else ""
kw = ""
m_kw = re.search(r"\*\*Keywords\*\*:(.*?)$", abstract_md, re.S)
if m_kw:
    kw = " ".join(m_kw.group(1).split())
    abstract_md = abstract_md[:m_kw.start()].strip()
abstract = md_to_tex(abstract_md).strip()

i_body = md.find("## 1 Introduction")
i_refs = md.find("## References")

body_md = md[i_body:i_refs].strip()
# pandoc maps ## to \subsection; demote so that "## N Title" becomes \section.
# Order matters: handle the shallowest level first, then the deeper ones.
body_md = re.sub(r"^##\s+", "# ", body_md, flags=re.M)
body_md = re.sub(r"^###\s+", "## ", body_md, flags=re.M)
body_md = re.sub(r"^####\s+", "### ", body_md, flags=re.M)
# strip the hand-written section numbers; LaTeX numbers them itself
body_md = re.sub(r"^#\s+\d+(?:\.\d+)*\.?\s+", "# ", body_md, flags=re.M)
body_md = re.sub(r"^##\s+\d+(?:\.\d+)*\.?\s+", "## ", body_md, flags=re.M)

body = md_to_tex(body_md)

# ---------------- references ----------------
refs = re.findall(r"^(\d+)\.\s+(.*?)(?=^\d+\.\s|\Z)", md[i_refs:], re.S | re.M)


# ---------------- transformations ----------------
def _take_braced(text, start):
    """Return (content, end_index) for a {...} group beginning at text[start] == '{'."""
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    return text[start + 1:], len(text)


def conv_table(m):
    head, inner = m.group(1), m.group(2)
    cap = ""
    # the caption contains nested braces (\textbf{Table 1.}), so match by balance, not by regex
    mc = re.search(r"\\caption\s*\{", inner)
    if mc:
        content, end = _take_braced(inner, mc.end() - 1)
        cap = content.strip()
        inner = inner[:mc.start()] + inner[end:]
    for t in ("\\endfirsthead", "\\endhead", "\\endfoot", "\\endlastfoot"):
        inner = inner.replace(t, "")
    inner = inner.replace("\\tabularnewline", "")
    # pandoc repeats the header for continuation pages; keep the first copy only
    tops = [mm.start() for mm in re.finditer(r"\\toprule", inner)]
    if len(tops) >= 2:
        second_top = tops[1]
        mid = inner.find("\\midrule", second_top)
        if mid > second_top:
            inner = inner[:second_top] + inner[mid + len("\\midrule"):]
    # an empty \toprule/\midrule pair left over at the end is dropped as well
    inner = re.sub(r"(\\bottomrule\s*)+$", "", inner.strip()) + "\n"
    inner = inner.rstrip()
    capt = f"\\caption{{{cap}}}\n" if cap else ""
    # shrink only when the table is wider than the text block; otherwise keep natural size
    return ("\\begin{table*}[t]\n\\centering\\footnotesize\n" + capt +
            "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
            f"\\begin{{tabular}}{{{head.strip()}}}\n{nowrap_cells(inner.strip())}\n\\end{{tabular}}}}\n"
            "\\end{table*}\n")


# keep numeric ranges and verdicts on one line inside tables
def nowrap_cells(block):
    block = re.sub(r"(\[[\-\d.,\s]+\])", r"\\mbox{\1}", block)
    block = block.replace("not quantized", "\\mbox{not quantized}")
    block = block.replace("parse rejected", "\\mbox{parse rejected}")
    return block


body, n_tbl = re.subn(r"\\begin\{longtable\}\[\]\{(.*?)\}(.*?)\\end\{longtable\}",
                      conv_table, body, flags=re.S)

# breakable \texttt so long identifiers do not overflow the column —
# but never inside tabular blocks, where breaks would fragment model names
def breakable_tt(m):
    inner = m.group(1)
    inner = inner.replace("\\_", "\\_\\allowbreak{}")
    inner = inner.replace(".", ".\\allowbreak{}")
    return "\\texttt{" + inner + "}"


_parts = re.split(r"(\\begin\{tabular\}.*?\\end\{tabular\})", body, flags=re.S)
body = "".join(
    p if p.startswith("\\begin{tabular}") else re.sub(r"\\texttt\{([^{}]*)\}", breakable_tt, p)
    for p in _parts)

_UNI = {
    "\u00d7": r"$\times$", "\u2013": "--", "\u2014": "---", "\u00b1": r"$\pm$",
    "\u2264": r"$\le$", "\u2265": r"$\ge$", "\u0394": r"$\Delta$",
    "\u00b0": r"$^{\circ}$", "\u00b7": r"$\cdot$", "\u2212": r"$-$",
    "\u2192": r"$\rightarrow$", "\u2260": r"$\neq$", "\u2248": r"$\approx$",
    "\u26a0\ufe0f": "Note:", "\u26a0": "Note:",
}


def normalise(t):
    for a, b in _UNI.items():
        t = t.replace(a, b)
    return t


body = normalise(body)
abstract = normalise(abstract)

body = body.replace(
    "mu = mean(train), sd = std(train), x_norm = (x - mu) / (sd + 1e-6)",
    "mu = mean(train), sd = std(train)\n  x_norm = (x - mu) / (sd + 1e-6)")
# pandoc 3.x emits \pandocbounded{\includegraphics[keepaspectratio,alt={...}]{path}};
# strip the wrapper and set an explicit width, otherwise images render at natural size.
body = re.sub(r"\\pandocbounded\{\s*\\includegraphics\[[^\]]*\]\{([^}]*)\}\s*\}",
              r"\\includegraphics[width=0.70\\columnwidth]{\1}", body)
body = re.sub(
    r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}",
    lambda m: m.group(0) if (m.group(1) or "").startswith("[width=")
    else "\\includegraphics[width=0.70\\columnwidth]{" + m.group(2) + "}",
    body)

# the pipeline schematic is drawn for full page width: put it in figure* (spans both columns)
def widen(m):
    block = m.group(0)
    if "fig0_pipeline" not in block:      # only the page-wide schematic spans both columns
        return block
    block = block.replace("\\begin{figure}", "\\begin{figure*}")
    block = block.replace("\\end{figure}", "\\end{figure*}")
    block = block.replace("[width=", "[width=")  # unchanged
    return block


body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", widen, body, flags=re.S)

authors = authors_line.replace("**", "").replace("(corresponding author)", "").strip()
authors = " ".join(authors.split())
authors_tex = authors.replace(",", " \\and ", 2)

bib = "{\\footnotesize\n\\begin{thebibliography}{99}\n"
for num, txt in refs:
    clean = " ".join(txt.split())
    clean = clean.replace("[V]", "").replace("[Software documentation]", "").strip()
    clean = normalise(clean)
    # escape characters that are special in LaTeX text mode (DOIs contain underscores)
    clean = clean.replace("\\_", "\x00").replace("_", "\\_").replace("\x00", "\\_")
    clean = clean.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
    bib += f"\\bibitem{{r{num}}} {clean}\n"
bib += "\\end{thebibliography}\n}"

PRE = (
    "\\RequirePackage{fix-cm}\n"
    "\\documentclass[twocolumn]{svjour3}\n"
    "\\smartqed\n"
    "\\usepackage{calc}\n"
    "\\usepackage{graphicx}\n"
    "\\usepackage{booktabs}\n"
    "\\usepackage{array}\n"
    "\\setlength{\\emergencystretch}{3em}\n" + "\\setlength{\\textfloatsep}{8pt plus 2pt minus 2pt}\n" + "\\setlength{\\floatsep}{6pt plus 1pt minus 1pt}\n" + "\\setlength{\\intextsep}{6pt plus 1pt minus 1pt}\n" + "\\setlength{\\abovedisplayskip}{4pt plus 1pt minus 1pt}\n"
    "\\providecommand{\\tightlist}{\\setlength{\\itemsep}{0pt}\\setlength{\\parskip}{0pt}}\n"
    "\\providecommand{\\pandocbounded}[1]{#1}\n"
    "\\providecommand{\\real}[1]{#1}\n"
    "\\journalname{Journal of Real-Time Image Processing}\n"
    "\\begin{document}\n"
)

tex = PRE
SHORT = "When Does Compression Pay Off?"
tex += "\\authorrunning{Y. Zhang et al.}\n"
tex += "\\titlerunning{" + SHORT + "}\n"
tex += "\\title{" + title + "}\n\n"
tex += "\\author{" + authors_tex + "}\n\n"
tex += "\\institute{" + affiliation + " \\at \\email{" + email + "}}\n\n"
tex += "\\date{Received: date / Accepted: date}\n\n"
tex += "\\maketitle\n\n"
tex += "\\begin{abstract}\n" + abstract + "\n\\keywords{" + kw + "}\n\\end{abstract}\n\n"
tex += body + "\n\n" + bib + "\n\\end{document}\n"

# svjour3 prints "Fig. N" / "Table N" itself: drop the duplicated label from the caption text
# leave the extension off so graphicx can pick Fig1.pdf (pdftex) or Fig1.eps (source package)
tex = re.sub(r"(\\includegraphics\[[^\]]*\]\{[^}]+?)\.(?:pdf|png|eps)\}", r"\1}", tex)

tex = re.sub(r"\\caption\{\\textbf\{(?:Fig\.|Table)\s+\d+[a-z]?\.?\}\s*", r"\\caption{", tex)

io.open(OUT, "w", encoding="utf-8", newline="\n").write(tex)
print(f"wrote {OUT}")
print(f"tables={n_tbl} refs={len(refs)} title={title[:60]}")
