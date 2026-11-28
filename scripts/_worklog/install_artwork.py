"""Install Springer-named artwork at the manuscript root and point the draft at it."""
import io
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("223.107.73.4", port=1606, username="ubuntu", timeout=20,
            allow_agent=True, look_for_keys=True)

cmd = ("cd /home/ubuntu/pqqp-overlap/docs/paper && "
       "cp figures/Fig1.pdf figures/Fig2.pdf figures/Fig3.pdf . && "
       "cp figures/Fig1.eps figures/Fig2.eps figures/Fig3.eps . && "
       "cp figures/fig3_speedup.png Fig1.png && "
       "cp figures/fig1_noop_scatter.png Fig2.png && "
       "cp figures/fig2_vit_ratio.png Fig3.png && "
       "ls -la Fig1.* Fig2.* Fig3.* | awk '{print $5, $9}'")
_, o, e = cli.exec_command(cmd, timeout=300)
print(o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace"))
cli.close()

# point the manuscript at the vector files
P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
for old, new in (("fig3_speedup.png", "Fig1.pdf"),
                 ("fig1_noop_scatter.png", "Fig2.pdf"),
                 ("fig2_vit_ratio.png", "Fig3.pdf")):
    s = s.replace(old, new)

# the asterisk and the CI note moved out of the artwork into the caption
s = s.replace("**Fig. 1** Precision ladder on the RTX 4090 D (batch = 1).",
              "**Fig. 1** Precision ladder on the RTX 4090 D (batch = 1). Error bars give the 95% confidence interval "
              "over 27 runs per architecture (nine datasets x three seeds). The asterisk marks the ViT INT8 engine, "
              "whose engine-size ratio is 1.00: INT8 was not applied, so the bar measures an FP32 engine")
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("draft now references:", sorted({x for x in ("Fig1.pdf", "Fig2.pdf", "Fig3.pdf") if x in s}))
