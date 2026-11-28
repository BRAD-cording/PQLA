"""Locate the LaTeX error line from the log and print the offending source context."""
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

m = re.search(r"^! (.+)$", log, re.M)
print("error:", m.group(1) if m else "none")
lm = re.search(r"^l\.(\d+)", log, re.M)
if lm:
    line = int(lm.group(1))
    print("line:", line)
    for i in range(max(0, line - 3), min(len(tex), line + 2)):
        print(f"{i+1:5d}| {tex[i][:170]}")
else:
    idx = log.find("!")
    print(log[max(0, idx - 200):idx + 400])
cli.close()
