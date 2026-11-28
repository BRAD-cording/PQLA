"""Check (a) how underscores render in tables, (b) per-section paragraph structure."""
import re
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("223.107.73.4", port=1606, username="ubuntu", timeout=20,
            allow_agent=True, look_for_keys=True)
sftp = cli.open_sftp()
with sftp.open("/home/ubuntu/pqqp-overlap/docs/paper/paper_svjour3.tex", "r") as fh:
    tex = fh.read().decode("utf-8")
sftp.close()
cli.close()

print("=== underscore rendering in tables ===")
for line in tex.splitlines():
    if "deit" in line or "swin_tiny" in line or "BuilderFlag" in line:
        print("  ", line.strip()[:150])

print("\n=== section / paragraph structure (from markdown) ===")
import io
md = io.open(r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md", encoding="utf-8").read()
blocks = re.split(r"^(#{1,3})\s+(.*)$", md, flags=re.M)
i = 1
while i < len(blocks) - 2:
    level, title, body = blocks[i], blocks[i + 1], blocks[i + 2]
    paras = [p for p in body.split("\n\n") if p.strip() and not p.strip().startswith("|")]
    words = [len(p.split()) for p in paras]
    print(f"{'#'*len(level):5s} {title[:44]:46s} paras={len(paras):2d} "
          f"words={sum(words):5d} max={max(words) if words else 0}")
    i += 3
