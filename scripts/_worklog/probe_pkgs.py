"""Test whether booktabs/array/float conflict with svjour3."""
import io
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK = "/home/ubuntu/pqqp-overlap/docs/paper/test_svj"
TECTONIC = "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic"

BASE = r"""\RequirePackage{fix-cm}
\documentclass[twocolumn]{svjour3}
\usepackage{graphicx}
{pkgs}\journalname{Journal of Real-Time Image Processing}
\begin{document}
\title{When Does Compression Pay Off? A Real-Time Serving Audit}
\author{Yibo Zhang \and Muhammad Syafiq bin Mohd Pozi \and Osman B Ghazali}
\institute{School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia \at \email{zhang\_yibo@ahsgs.uum.edu.my}}
\date{Received: date / Accepted: date}
\maketitle
\begin{abstract}
Hello world, with 1.60x speedup.
\end{abstract}
Body.
\end{document}
"""

CASES = {
    "p_none": "",
    "p_booktabs": "\\usepackage{booktabs}\n",
    "p_array": "\\usepackage{array}\n",
    "p_float": "\\usepackage{float}\n",
    "p_all3": "\\usepackage{booktabs}\n\\usepackage{array}\n\\usepackage{float}\n",
}

for name, pkgs in CASES.items():
    body = BASE.replace("{pkgs}", pkgs)
    p = os.path.join(WORK, f"{name}.tex")
    io.open(p, "w", encoding="utf-8", newline="\n").write(body)
    r = subprocess.run([TECTONIC, "-X", "compile", f"{name}.tex"], cwd=WORK,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = r.stdout.decode("utf-8", "replace")
    ok = "error" not in out.lower()
    print(f"{name:14s} {'OK' if ok else 'FAIL'}")
    if not ok:
        for line in out.splitlines():
            if line.startswith("!"):
                print("   ", line.strip())
                break
