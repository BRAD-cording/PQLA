"""Patch make_figures.py on the server for Springer artwork rules.

  * Helvetica/Arial lettering, every label >= 8 pt
  * save Fig1.eps / Fig2.eps / Fig3.eps (Springer file naming) alongside PDF/PNG
"""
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
    src = fh.read().decode("utf-8")

# 1) fonts and minimum size
src = src.replace('"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,',
                  '"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,')
src = src.replace('"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,',
                  '"xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,\n'
                  '    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],\n'
                  '    "axes.linewidth": 0.6, "savefig.bbox": "tight",')

# 2) raise every sub-8pt text size
src = re.sub(r"fontsize=(6\.\d|7(\.\d)?)\b", "fontsize=8", src)
src = re.sub(r"title_fontsize=(6\.\d|7(\.\d)?)\b", "title_fontsize=8", src)

# 3) Springer-named EPS/PDF for each figure
SPRINGER = {"fig1_noop_scatter": "Fig2", "fig2_vit_ratio": "Fig3", "fig3_speedup": "Fig1"}
for stem, name in SPRINGER.items():
    anchor = f'fig.savefig(os.path.join(OUT, "{stem}.png"), dpi=300)'
    extra = (anchor + "\n"
             f'fig.savefig(os.path.join(OUT, "{name}.eps"))\n'
             f'fig.savefig(os.path.join(OUT, "{name}.pdf"))')
    if anchor in src:
        src = src.replace(anchor, extra)
        print("added eps/pdf export for", name)

with sftp.open(PATH, "w") as fh:
    fh.write(src.encode("utf-8"))
sftp.close()

_, o, e = cli.exec_command("cd /home/ubuntu/pqqp-overlap && ~/miniforge3/envs/pqqp/bin/python "
                           "code/make_figures.py 2>&1 | tail -4", timeout=1800)
print(o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace"))
_, o, _ = cli.exec_command("cd /home/ubuntu/pqqp-overlap/docs/paper/figures && ls -la Fig*.eps Fig*.pdf 2>/dev/null",
                           timeout=120)
print(o.read().decode("utf-8", "replace"))
cli.close()
