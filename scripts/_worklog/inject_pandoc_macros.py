"""Inject pandoc-required macros into the svjour3 source, then compile."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("223.107.73.4", port=1606, username="ubuntu", timeout=20,
            allow_agent=True, look_for_keys=True)

path = "/home/ubuntu/pqqp-overlap/docs/paper/paper_svjour3.tex"
sftp = cli.open_sftp()
with sftp.open(path, "r") as fh:
    tex = fh.read().decode("utf-8")

PRELUDE = (
    "\\usepackage{calc}\n"
    "\\providecommand{\\tightlist}{\\setlength{\\itemsep}{0pt}\\setlength{\\parskip}{0pt}}\n"
    "\\providecommand{\\pandocbounded}[1]{#1}\n"
    "\\providecommand{\\real}[1]{#1}\n"
)

if "\\usepackage{calc}" not in tex:
    tex = tex.replace("\\begin{document}", PRELUDE + "\n\\begin{document}", 1)
    print("calc + macros injected")
else:
    print("already injected")

with sftp.open(path, "w") as fh:
    fh.write(tex.encode("utf-8"))
sftp.close()

cmd = ("cd /home/ubuntu/pqqp-overlap/docs/paper && "
       "/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic -X compile paper_svjour3.tex "
       "--keep-logs 2>&1 | grep -v downloading | tail -10")
_, o, e = cli.exec_command(cmd, timeout=1800)
print((o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")).strip())
cli.close()
