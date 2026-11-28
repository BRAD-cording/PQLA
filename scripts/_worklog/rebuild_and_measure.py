"""Rebuild the manuscript, then report page count and how full the last pages are."""
import subprocess
import sys

import fitz

PAPER = "/home/ubuntu/pqqp-overlap/docs/paper"
PY = "/home/ubuntu/miniforge3/envs/pqqp/bin/python"
TECT = "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic"

subprocess.run([PY, "../../scripts/build_svjour3.py"], cwd=PAPER, check=True,
               stdout=subprocess.DEVNULL)
subprocess.run([TECT, "-X", "compile", "paper_svjour3.tex", "--keep-logs"],
               cwd=PAPER, capture_output=True)

log = open(f"{PAPER}/paper_svjour3.log", "r", errors="replace").read()
for line in log.splitlines():
    if "Output written" in line or line.startswith("!"):
        print(line.strip())

doc = fitz.open(f"{PAPER}/paper_svjour3.pdf")
print("pages:", doc.page_count)
for k in range(max(0, doc.page_count - 2), doc.page_count):
    t = doc[k].get_text().strip()
    print(f"  p{k+1}: chars={len(t)} first={t.splitlines()[0][:60] if t else '(empty)'}")
