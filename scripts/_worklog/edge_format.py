"""Show the exact performance-summary format printed by this trtexec build."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("192.168.3.42", port=22, username="brad", password="12345678", timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

_, o, _ = cli.exec_command(
    "/usr/src/tensorrt/bin/trtexec --onnx=/home/brad/pqqp_edge/bloodmnist_vit_s0_i28_e30_b1.onnx "
    "--fp16 --iterations=500 --warmUp=200 --avgRuns=500 --percentile=99 --noDataTransfers "
    "> /tmp/te2.log 2>&1; grep -E 'Latency|Throughput|percentile' /tmp/te2.log | tail -6",
    timeout=1800)
print(o.read().decode("utf-8", "replace"))
cli.close()
