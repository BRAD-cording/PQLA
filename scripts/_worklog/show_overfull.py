"""Show the source lines behind the largest overfull boxes."""
import io
import re
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("223.107.73.4", port=1606, username="ubuntu", timeout=20,
            allow_agent=True, look_for_keys=True)

BASE = "/home/ubuntu/pqqp-overlap/docs/paper"
sftp = cli.open_sftp()
with sftp.open(BASE + "/paper_svjour3.log", "r") as fh:
    log = fh.read().decode("utf-8", "replace")
with sftp.open(BASE + "/paper_svjour3.tex", "r") as fh:
    tex = fh.read().decode("utf-8").splitlines()
sftp.close()

rows = []
for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\) in paragraph at lines (\d+)--(\d+)", log):
    rows.append((float(m.group(1)), int(m.group(2))))
rows.sort(reverse=True)
print(f"overfull blocks: {len(rows)}\n")
for width, line in rows[:3]:
    print(f"--- {width:.1f}pt at line {line}")
    for i in range(max(0, line - 2), min(len(tex), line + 1)):
        print(f"{i+1:5d}| {tex[i][:180]}")
    print()
cli.close()
