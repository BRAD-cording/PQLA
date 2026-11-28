"""Capture the END of a trtexec run, where the failure reason is printed."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("192.168.3.42", port=22, username="brad", password="12345678", timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

_, o, _ = cli.exec_command(
    "/usr/src/tensorrt/bin/trtexec --onnx=/home/brad/pqqp_edge/bloodmnist_r18_s0_i28_e30_b1.onnx "
    "--fp32 --iterations=50 > /tmp/te.log 2>&1; echo EXIT=$?; tail -18 /tmp/te.log",
    timeout=1800)
print(o.read().decode("utf-8", "replace"))
cli.close()
