"""Remove in-figure titles and footnotes (Springer: no titles/captions inside artwork)."""
import re
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("223.107.73.4", port=1606, username="ubuntu", timeout=20,
            allow_agent=True, look_for_keys=True)

PATH = "/home/ubuntu/pqqp-overlap/code/make_figures.py"
sftp = cli.open_sftp()
with sftp.open(PATH, "r") as fh:
    lines = fh.read().decode("utf-8").splitlines()

out, dropped = [], 0
for ln in lines:
    if ln.lstrip().startswith(("ax.set_title(", "axs", "fig.text(")) or "set_title(" in ln:
        # keep multi-line calls intact: drop until parentheses balance
        if ln.count("(") > ln.count(")"):
            depth = ln.count("(") - ln.count(")")
            dropped += 1
            continue_pending = True
            out.append("# removed in-figure title/footnote: " + ln.strip()[:60])
            continue
        dropped += 1
        out.append("# removed in-figure title/footnote: " + ln.strip()[:60])
        continue
    if out and out[-1].startswith("# removed in-figure") and (ln.count(")") > ln.count("(") or ln.strip().startswith('"')):
        # continuation line of a removed call
        if ln.strip().endswith(")") or ln.strip().endswith('")'):
            continue
    out.append(ln)

src = "\n".join(out) + "\n"
with sftp.open(PATH, "w") as fh:
    fh.write(src.encode("utf-8"))
sftp.close()
print("removed", dropped, "title/footnote calls")

_, o, e = cli.exec_command("cd /home/ubuntu/pqqp-overlap && ~/miniforge3/envs/pqqp/bin/python "
                           "code/make_figures.py 2>&1 | tail -5", timeout=1800)
print(o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace"))
cli.close()
