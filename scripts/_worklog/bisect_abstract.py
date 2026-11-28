"""Bisect the abstract: compile one paragraph at a time to find the offending one."""
import io
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PAPER = "/home/ubuntu/pqqp-overlap/docs/paper"
TEX = os.path.join(PAPER, "paper_svjour3.tex")
WORK = os.path.join(PAPER, "test_svj")
TECTONIC = "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic"

tex = io.open(TEX, encoding="utf-8").read()
head = tex[:tex.index("\\begin{abstract}")]
start = tex.index("\\begin{abstract}") + len("\\begin{abstract}")
end = tex.index("\\end{abstract}")
block = tex[start:end]

# split into paragraphs (blank-line separated), keep the \keywords line with the last
paras = [p.strip() for p in block.split("\n\n") if p.strip()]
print(f"{len(paras)} paragraphs in abstract")

for i, p in enumerate(paras, 1):
    body = head + "\\begin{abstract}\n" + p + "\n\\end{abstract}\n\nBody.\n\\end{document}\n"
    path = os.path.join(WORK, f"ta{i}.tex")
    io.open(path, "w", encoding="utf-8", newline="\n").write(body)
    r = subprocess.run([TECTONIC, "-X", "compile", f"ta{i}.tex"],
                       cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok = "error" not in r.stdout.decode("utf-8", "replace").lower()
    print(f"para {i}: {'OK' if ok else 'FAIL'}  ({p[:70]!r})")
    if not ok:
        log = os.path.join(WORK, f"ta{i}.log")
        if os.path.exists(log):
            lines = io.open(log, encoding="utf-8", errors="replace").read().splitlines()
            ctx = [l for l in lines if l.startswith("!") or l.startswith("l.")]
            print("   log:", " | ".join(ctx[:4]))
