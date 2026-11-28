"""Run one trtexec command and show the real error line."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("192.168.3.42", port=22, username="brad", password="12345678", timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

cmds = [
    "/usr/src/tensorrt/bin/trtexec --onnx=/home/brad/pqqp_edge/bloodmnist_r18_s0_i28_e30_b1.onnx --fp32 --iterations=50 2>&1 | head -12",
    "echo '=== with timing flags ==='",
    "/usr/src/tensorrt/bin/trtexec --onnx=/home/brad/pqqp_edge/bloodmnist_r18_s0_i28_e30_b1.onnx --fp32 "
    "--iterations=50 --avgRuns=50 --percentile=99 --noDataTransfers 2>&1 | head -12",
]
for c in cmds:
    _, o, _ = cli.exec_command(c, timeout=600)
    print(o.read().decode("utf-8", "replace")[:1200])
    print("-" * 60)
cli.close()
