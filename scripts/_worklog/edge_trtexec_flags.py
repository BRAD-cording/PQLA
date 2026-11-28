"""Check which trtexec flags this build actually supports."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect("192.168.3.42", port=22, username="brad", password="12345678", timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

_, o, _ = cli.exec_command(
    "/usr/src/tensorrt/bin/trtexec --help 2>&1 | grep -E 'noDataTransfers|percentile|printInterval|avgRuns|iterations|warmUp|loadEngine|duration|useSpinWait' | head -20",
    timeout=120)
print(o.read().decode("utf-8", "replace"))
cli.close()
