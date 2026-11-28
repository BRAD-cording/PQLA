"""Minimal incremental probes from the working t1, adding one element at a time."""
import io
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK = "/home/ubuntu/pqqp-overlap/docs/paper/test_svj"
TECTONIC = "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic"

HEAD = r"""\RequirePackage{fix-cm}
\documentclass[twocolumn]{svjour3}
\usepackage{graphicx}
\journalname{Journal of Real-Time Image Processing}
\begin{document}
\title{When Does Compression Pay Off? A Real-Time Serving Audit}
\author{Yibo Zhang \and Muhammad Syafiq bin Mohd Pozi \and Osman B Ghazali}
\institute{School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia \at \email{zhang\_yibo@ahsgs.uum.edu.my}}
"""

CASES = {
    "a_nodate_noabs": HEAD + "\\maketitle\nBody.\n\\end{document}\n",
    "b_date": HEAD + "\\date{Received: date / Accepted: date}\n\\maketitle\nBody.\n\\end{document}\n",
    "c_abs_plain": HEAD + "\\maketitle\n\\begin{abstract}\nHello world.\n\\end{abstract}\nBody.\n\\end{document}\n",
    "d_abs_keywords": HEAD + "\\maketitle\n\\begin{abstract}\nHello world.\n\\keywords{edge deployment; TensorRT}\n\\end{abstract}\nBody.\n\\end{document}\n",
    "e_abs_real_head": HEAD + "\\maketitle\n\\begin{abstract}\nDeploying a medical image classifier to an edge device usually means compressing it.\n\\end{abstract}\nBody.\n\\end{document}\n",
}

for name, body in CASES.items():
    p = os.path.join(WORK, f"{name}.tex")
    io.open(p, "w", encoding="utf-8", newline="\n").write(body)
    r = subprocess.run([TECTONIC, "-X", "compile", f"{name}.tex"], cwd=WORK,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = r.stdout.decode("utf-8", "replace")
    ok = "error" not in out.lower()
    print(f"{name:22s} {'OK' if ok else 'FAIL'}")
    if not ok:
        for line in out.splitlines():
            if line.startswith("!") or line.startswith("l."):
                print("   ", line.strip())
                break
