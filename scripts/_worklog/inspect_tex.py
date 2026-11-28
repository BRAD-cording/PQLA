"""Inspect heading commands and figure environment in the generated .tex."""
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

print("--- heading commands ---")
for m in re.finditer(r"\\(section|subsection|subsubsection|paragraph)\{([^}]*)\}", tex):
    print(f"{m.group(1):14s} {m.group(2)[:60]}")
print("\n--- figure environments ---")
for m in re.finditer(r"\\begin\{(figure\*?)\}", tex):
    print(m.group(1))
print("\n--- includegraphics lines ---")
for line in tex.splitlines():
    if "includegraphics" in line:
        print(line.strip()[:120])
cli.close()
