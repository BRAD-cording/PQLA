"""Upload the trtexec driver and run it on the Orin (long-running)."""
import sys
import time

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.42", "brad", "12345678"
cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=22, username=USER, password=PWD, timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)

sftp = cli.open_sftp()
sftp.put(r"D:\Harness\pqqp-overlap\edge_bundle\edge_run.py", "pqqp_edge/edge_run.py")
sftp.close()
print("uploaded edge_run.py")

t0 = time.time()
_, o, e = cli.exec_command("cd ~/pqqp_edge && python3 edge_run.py 2>&1 | tail -40", timeout=5400)
out = o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")
print(out)
print(f"elapsed {time.time()-t0:.0f}s")

try:
    sftp = cli.open_sftp()
    sftp.get("pqqp_edge/realtime_orin.json", r"D:\Harness\pqqp-overlap\experiments\realtime\realtime_orin.json")
    sftp.close()
    print("downloaded realtime_orin.json")
except Exception as exc:  # noqa: BLE001
    print("download failed:", str(exc)[:120])
cli.close()
