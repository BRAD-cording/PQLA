"""Locate trtexec and check available memory headroom on the Orin."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("192.168.3.42", port=22, username="brad", password="12345678", timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

CMDS = [
    "which trtexec || ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || find / -name trtexec -type f -maxdepth 6 2>/dev/null | head -3",
    "trtexec --version 2>&1 | head -3 || /usr/src/tensorrt/bin/trtexec --version 2>&1 | head -3",
    "free -m | head -2",
    "nvpmodel -q 2>/dev/null | head -6",
    "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null",
]
for c in CMDS:
    _, o, e = cli.exec_command(c, timeout=120)
    out = (o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")).strip()
    print(f"$ {c[:60]}\n{out}\n")
cli.close()
