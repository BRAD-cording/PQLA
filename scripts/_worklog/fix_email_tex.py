"""Fix the email underscore in the svjour3 source and compile."""
import io
import subprocess
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.11", "hp", "zhangyb158"
# NOTE: compiling happens on the 4090 build server, not the laptop.
HOST, USER, PWD = "223.107.73.4", "ubuntu", None

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=1606, username=USER, timeout=20,
            allow_agent=True, look_for_keys=True)

sftp = cli.open_sftp()
path = "/home/ubuntu/pqqp-overlap/docs/paper/paper_svjour3.tex"
with sftp.open(path, "r") as fh:
    tex = fh.read().decode("utf-8")

bad = "zhang\\\\_yibo"   # double backslash from earlier sed
good = "zhang\\_yibo"    # single backslash: correct LaTeX escape
n = tex.count(bad) + tex.count("zhang_yibo")
tex = tex.replace(bad, good).replace("zhang_yibo", good)
print(f"fixed {n} occurrences of the email underscore")

with sftp.open(path, "w") as fh:
    fh.write(tex.encode("utf-8"))
sftp.close()

cmd = ("cd /home/ubuntu/pqqp-overlap/docs/paper && "
       "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic -X compile paper_svjour3.tex "
       "--keep-logs 2>&1 | grep -v downloading | tail -8")
_, o, e = cli.exec_command(cmd, timeout=1800)
print((o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")).strip())
_, o, _ = cli.exec_command(
    "cd /home/ubuntu/pqqp-overlap/docs/paper && grep -a 'Output written' paper_svjour3.log; "
    "ls -la paper_svjour3.pdf 2>/dev/null", timeout=120)
print(o.read().decode("utf-8", "replace").strip())
cli.close()
